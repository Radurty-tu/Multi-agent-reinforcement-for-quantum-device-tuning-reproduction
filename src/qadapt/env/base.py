"""Shared bookkeeping for batched array-tuning environments.

Subclasses implement only the device-specific parts:
  * ``_sample_devices(idx)``: new device(s); must set ``_target``, ``_range``, ``_dscale``, ``_v``
    for rows ``idx`` (normalized voltages in [-1, 1], agent order [plungers..., barriers...]).
  * ``_render(idx) -> (len(idx), N-1, H, H) float32``: acquire the pair CSDs at the current voltages.
  * optionally ``_voltages_changed(idx)`` and ``_extra_ground_truth()``.
Everything in this file is contract logic (docs/interface.md) and is shared by all envs.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .interface import EnvConfig, StepResult
from .rewards import barrier_reward, converged, plunger_reward


class BatchedTuningEnv:
    def __init__(self, config: EnvConfig):
        if config.n_dots < 2:
            raise ValueError("n_dots must be >= 2")
        if config.reward_mode not in ("gate", "dot"):
            raise ValueError("reward_mode must be 'gate' or 'dot'")
        if config.num_envs < 1 or config.img_size < 4 or config.max_steps < 1:
            raise ValueError("num_envs >= 1, img_size >= 4 and max_steps >= 1 required")
        self.config = config
        self.n_dots = N = config.n_dots
        self.num_envs = B = config.num_envs
        self._rng = np.random.default_rng(config.seed)
        A = 2 * N - 1
        self._v = np.zeros((B, A))          # normalized voltages
        self._target = np.zeros((B, A))     # normalized target voltages
        self._range = np.ones((B, A))       # tuning range (simulator volts)
        self._dscale = np.ones((B, A))      # multiplies |dv| in simulator volts to get reward distance
        self._best = np.ones((B, A))
        self._best_joint = np.ones(B)
        self._step = np.zeros(B, dtype=np.int64)
        self._n_csd = np.zeros(B, dtype=np.int64)
        self._started = False
        H = config.img_size
        self._obs_cache = {
            "plunger_img": np.zeros((B, N, 2, H, H), np.float32),
            "plunger_v": np.zeros((B, N), np.float32),
            "barrier_img": np.zeros((B, N - 1, 1, H, H), np.float32),
            "barrier_v": np.zeros((B, N - 1), np.float32),
            "csd": np.zeros((B, N - 1, H, H), np.float32),
        }

    # ------------------------------------------------------------------ subclass hooks
    def _sample_devices(self, idx: np.ndarray) -> None:
        raise NotImplementedError

    def _render(self, idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _voltages_changed(self, idx: np.ndarray) -> None:
        pass

    def _dot_response(self) -> np.ndarray:
        """(B, N, 2N-1): change of each dot's continuous charge per simulator volt of each gate.
        Used by reward_mode="dot". Default: each plunger moves only its own dot (no cross-talk)."""
        B, N = self.num_envs, self.n_dots
        r = np.zeros((B, N, 2 * N - 1))
        r[:, np.arange(N), np.arange(N)] = self._dscale[:, :N]
        return r

    def _extra_ground_truth(self) -> Dict[str, np.ndarray]:
        return {}

    # ------------------------------------------------------------------ episode management
    def _sample(self, idx: np.ndarray) -> None:
        self._sample_devices(idx)
        if not self.config.use_barriers:
            self._v[idx, self.n_dots:] = self._target[idx, self.n_dots:]
        self._voltages_changed(idx)
        self._step[idx] = 0
        self._n_csd[idx] = self.n_dots - 1  # the reset observation is one measurement cycle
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
        self._v[:, :N] = np.clip(a_p, -1, 1)
        if cfg.use_barriers:
            self._v[:, N:] = np.clip(a_b, -1, 1)
        all_idx = np.arange(B)
        self._voltages_changed(all_idx)
        self._step += 1
        self._n_csd += N - 1

        frac = self._dist_frac()
        d_volts = frac * self._range * self._dscale
        if cfg.reward_mode == "dot":
            # device-state error: dot i's continuous-charge error (electrons) caused by all gates
            signed = (self._v - self._target) / 2.0 * self._range            # simulator volts
            d_plunger = np.abs(np.einsum("bng,bg->bn", self._dot_response(), signed))
        else:
            d_plunger = d_volts[:, :N]
        reward = {
            "plunger": plunger_reward(d_plunger),
            "barrier": barrier_reward(d_volts[:, N:]) if cfg.use_barriers
            else np.ones((B, N - 1), np.float32),
        }
        self._best = np.minimum(self._best, frac)
        self._best_joint = np.minimum(self._best_joint, frac.mean(axis=1))
        if cfg.terminate_radius is None:
            terminated = np.zeros(B, dtype=bool)
        else:
            terminated = np.max(frac, axis=1) <= cfg.terminate_radius
        truncated = (self._step >= cfg.max_steps) & ~terminated
        info = {
            "dist_frac": frac.astype(np.float32),
            "converged": converged(frac),
            "score": (1.0 - self._best.mean(axis=1)).astype(np.float32),
            "best_joint_dist": self._best_joint.astype(np.float32),
            "n_csd": self._n_csd.copy(),
            "episode_step": self._step.copy(),
        }
        done = terminated | truncated
        if cfg.autoreset and done.any():
            self._sample(np.flatnonzero(done))
        self._measure(all_idx)  # every env takes a new measurement cycle (fresh episode on done slots)
        return StepResult(self._obs(), reward, terminated, truncated, info)

    def gate_ranges(self) -> np.ndarray:
        """(B, 2N-1) tuning range of each gate in simulator volts. Public instrument metadata (the
        voltage limits an experimenter sets), not target information; normalized +-1 = range ends."""
        return self._range.astype(np.float32).copy()

    def ground_truth(self) -> Dict[str, np.ndarray]:
        gt = {
            "target_v": self._target.astype(np.float32),
            "lever_arm": self._dscale.astype(np.float32),
            "tuning_range": self._range.astype(np.float32),
        }
        gt.update(self._extra_ground_truth())
        return gt

    # ------------------------------------------------------------------ observations
    def _measure(self, idx: np.ndarray) -> None:
        """Acquire the N-1 pair CSDs for envs ``idx`` and store them in the observation cache."""
        N = self.n_dots
        csd = self._render(idx)                 # csd[:, k]: rows sweep P_k, columns sweep P_{k+1}
        csd_t = csd.swapaxes(-1, -2)            # rows sweep P_{k+1}
        # Orient every plunger channel so the agent's OWN gate is the row axis (shared weights must
        # know which axis they control). ch0 = left pair (P_{i-1}, P_i) transposed, ch1 = right pair
        # (P_i, P_{i+1}); edge plungers get their single oriented CSD in both channels.
        ch0 = np.concatenate([csd[:, :1], csd_t], axis=1)
        ch1 = np.concatenate([csd, csd_t[:, -1:]], axis=1)
        c = self._obs_cache
        c["plunger_img"][idx] = np.stack([ch0, ch1], axis=2)
        c["plunger_v"][idx] = self._v[idx, :N]
        c["barrier_img"][idx] = csd[:, :, None]
        c["barrier_v"][idx] = self._v[idx, N:]
        c["csd"][idx] = csd

    def _obs(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._obs_cache.items()}
