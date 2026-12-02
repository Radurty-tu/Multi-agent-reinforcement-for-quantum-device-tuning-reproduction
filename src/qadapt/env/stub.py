"""Stub environment: exact interface, no physics.

Purpose: let the trainer and baselines be built and debugged before the QArray env exists.
It is *learnable*: each pair CSD contains a Gaussian blob whose position encodes the
(target - current) offset of the two plungers, plus a faint horizontal line encoding the
barrier offset. A correct PPO implementation should drive the stub to convergence quickly;
a broken one will not. No cross-talk, no noise model, no device physics.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .interface import EnvConfig, StepResult
from .rewards import barrier_reward, converged, plunger_reward


class StubArrayEnv:
    def __init__(self, config: EnvConfig):
        if config.n_dots < 2:
            raise ValueError("n_dots must be >= 2")
        self.config = config
        self.n_dots = config.n_dots
        self.num_envs = config.num_envs
        self._rng = np.random.default_rng(config.seed)
        B, N = self.num_envs, self.n_dots
        self._n_agents = 2 * N - 1
        self._v = np.zeros((B, self._n_agents))        # normalized voltages, [plungers, barriers]
        self._target = np.zeros((B, self._n_agents))
        self._range = np.zeros((B, self._n_agents))    # tuning range in simulator volts
        self._lever = np.ones((B, self._n_agents))
        self._best = np.ones((B, self._n_agents))      # best-so-far dist_frac
        self._best_joint = np.ones(B)                  # best-so-far mean dist_frac of the joint state
        self._step = np.zeros(B, dtype=np.int64)
        self._n_csd = np.zeros(B, dtype=np.int64)
        self._started = False
        H = config.img_size
        self._obs_cache = {                            # last measurement per env
            "plunger_img": np.zeros((B, N, 2, H, H), np.float32),
            "plunger_v": np.zeros((B, N), np.float32),
            "barrier_img": np.zeros((B, N - 1, 1, H, H), np.float32),
            "barrier_v": np.zeros((B, N - 1), np.float32),
            "csd": np.zeros((B, N - 1, H, H), np.float32),
        }
        g = np.linspace(-1.0, 1.0, config.img_size)
        self._grid_r, self._grid_c = np.meshgrid(g, g, indexing="ij")

    # ------------------------------------------------------------------ episode management
    def _sample(self, idx: np.ndarray) -> None:
        N, n = self.n_dots, len(idx)
        rng = self._rng
        self._range[idx, :N] = rng.uniform(80.0, 100.0, (n, N))
        self._range[idx, N:] = rng.uniform(20.0, 30.0, (n, N - 1))
        self._lever[idx] = rng.uniform(0.95, 1.0, (n, self._n_agents))
        self._target[idx] = rng.uniform(-0.6, 0.6, (n, self._n_agents))
        self._v[idx] = rng.uniform(-1.0, 1.0, (n, self._n_agents))
        if not self.config.use_barriers:
            self._v[idx, N:] = self._target[idx, N:]
        self._step[idx] = 0
        self._n_csd[idx] = N - 1  # the reset observation is one measurement cycle
        frac = self._dist_frac()[idx]
        self._best[idx] = frac
        self._best_joint[idx] = frac.mean(axis=1)

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        idx = np.arange(self.num_envs)
        self._sample(idx)
        self._measure(idx)
        self._started = True
        return self._obs()

    def reset_done(self, mask: np.ndarray) -> Dict[str, np.ndarray]:
        """Reset and re-measure only the masked envs; other envs keep their last observation."""
        if not self._started:
            raise RuntimeError("call reset() before reset_done()")
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        if len(idx):
            self._sample(idx)
            self._measure(idx)
        return self._obs()

    # ------------------------------------------------------------------ dynamics
    def _dist_frac(self) -> np.ndarray:
        return np.abs(self._v - self._target) / 2.0  # normalized span [-1, 1] has width 2

    def step(self, actions: Dict[str, np.ndarray]) -> StepResult:
        B, N, cfg = self.num_envs, self.n_dots, self.config
        if not self._started:
            raise RuntimeError("call reset() before step()")
        a_p = np.asarray(actions["plunger"], dtype=np.float64)
        a_b = np.asarray(actions["barrier"], dtype=np.float64)
        if a_p.shape != (B, N) or a_b.shape != (B, N - 1):
            raise ValueError(f"bad action shapes {a_p.shape}, {a_b.shape}; want {(B, N)}, {(B, N - 1)}")
        if not (np.all(np.isfinite(a_p)) and np.all(np.isfinite(a_b))):
            raise ValueError("actions must be finite")
        a_p, a_b = np.clip(a_p, -1, 1), np.clip(a_b, -1, 1)
        self._v[:, :N] = a_p
        if cfg.use_barriers:
            self._v[:, N:] = a_b
        self._step += 1
        self._n_csd += N - 1

        frac = self._dist_frac()
        d_volts = frac * self._range * self._lever  # paper: distance rescaled by hidden lever arm
        reward = {
            "plunger": plunger_reward(d_volts[:, :N]),
            "barrier": barrier_reward(d_volts[:, N:]) if cfg.use_barriers
            else np.ones((B, N - 1), np.float32),
        }
        self._best = np.minimum(self._best, frac)
        self._best_joint = np.minimum(self._best_joint, frac.mean(axis=1))
        conv = converged(frac)
        if cfg.terminate_radius is None:
            terminated = np.zeros(B, dtype=bool)
        else:
            terminated = np.max(frac, axis=1) <= cfg.terminate_radius
        truncated = (self._step >= cfg.max_steps) & ~terminated
        info = {
            "dist_frac": frac.astype(np.float32),
            "converged": conv,
            "score": (1.0 - self._best.mean(axis=1)).astype(np.float32),
            "best_joint_dist": self._best_joint.astype(np.float32),
            "n_csd": self._n_csd.copy(),
            "episode_step": self._step.copy(),
        }
        done = terminated | truncated
        if cfg.autoreset and done.any():
            self._sample(np.flatnonzero(done))
        self._measure(np.arange(B))  # every env takes a new measurement cycle (fresh episode on done slots)
        return StepResult(self._obs(), reward, terminated, truncated, info)

    def ground_truth(self) -> Dict[str, np.ndarray]:
        return {
            "target_v": self._target.astype(np.float32),
            "lever_arm": self._lever.astype(np.float32),
            "tuning_range": self._range.astype(np.float32),
        }

    # ------------------------------------------------------------------ observations
    def _measure(self, idx: np.ndarray) -> None:
        """Acquire the N-1 pair CSDs for envs ``idx`` and store them in the observation cache."""
        N, H, n = self.n_dots, self.config.img_size, len(idx)
        off = self._target[idx] - self._v[idx]        # (n, 2N-1), in [-2, 2]
        pos = np.tanh(2.0 * off) * 0.9                # compress into the image, finer near target
        csd = np.empty((n, N - 1, H, H), np.float32)
        for k in range(N - 1):
            r0 = pos[:, k][:, None, None]             # rows <- plunger k
            c0 = pos[:, k + 1][:, None, None]         # cols <- plunger k+1
            blob = np.exp(-((self._grid_r - r0) ** 2 + (self._grid_c - c0) ** 2) / (2 * 0.08**2))
            line = 0.5 * np.exp(-((self._grid_r - pos[:, N + k][:, None, None]) ** 2) / (2 * 0.03**2))
            noise = 0.05 * self._rng.standard_normal((n, H, H))
            csd[:, k] = (blob + line + noise).astype(np.float32)
        left = np.concatenate([csd[:, :1], csd], axis=1)   # plunger i: left pair (i-1, i)
        right = np.concatenate([csd, csd[:, -1:]], axis=1)  # plunger i: right pair (i, i+1)
        c = self._obs_cache
        c["plunger_img"][idx] = np.stack([left, right], axis=2)  # edges get their single CSD twice
        c["plunger_v"][idx] = self._v[idx, :N]
        c["barrier_img"][idx] = csd[:, :, None]
        c["barrier_v"][idx] = self._v[idx, N:]
        c["csd"][idx] = csd

    def _obs(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._obs_cache.items()}
