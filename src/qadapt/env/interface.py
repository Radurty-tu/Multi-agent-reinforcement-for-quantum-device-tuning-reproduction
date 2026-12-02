"""Environment contract shared by the simulator (env side) and the learners (rl/baselines side).

Everything is batched over ``num_envs`` independent devices (B). For an N-dot chain there
are N plunger agents and N-1 barrier agents, and one measurement cycle acquires the N-1
charge stability diagrams (CSDs) of neighbouring plunger pairs. Full description and
rationale: docs/interface.md. Change this file only by agreement of both sides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol

import numpy as np

from .rewards import CONVERGENCE_RADII

ROLES = ("plunger", "barrier")

# Observation keys -> shape templates (B = num_envs, N = n_dots, H = W = img_size)
OBS_KEYS = {
    "plunger_img": ("B", "N", 2, "H", "W"),   # [left CSD, right CSD]; edge plungers duplicate their one CSD
    "plunger_v": ("B", "N"),                  # current normalized voltage in [-1, 1]
    "barrier_img": ("B", "N-1", 1, "H", "W"), # the CSD of the barrier's two neighbouring plungers
    "barrier_v": ("B", "N-1"),
    "csd": ("B", "N-1", "H", "W"),            # raw pair scans (for virtualization / logging)
}

# Info keys that every step() must return (all arrays, leading dim B)
INFO_KEYS = {
    "dist_frac": ("B", "2N-1"),     # |v - v*| / tuning range, agents ordered [plungers..., barriers...]
    "converged": ("B", 3),          # all agents within CONVERGENCE_RADII (2%, 5%, 10%)
    "score": ("B",),                # 1 - mean_i(best-so-far dist_frac_i): paper Fig. 3 metric, per-agent minima
    "best_joint_dist": ("B",),      # min over episode of mean_i(current dist_frac_i): best simultaneous state
    "n_csd": ("B",),                # cumulative CSD acquisitions this episode (incl. the reset scan)
    "episode_step": ("B",),         # steps taken this episode (before any autoreset)
}


@dataclass
class EnvConfig:
    n_dots: int = 4
    num_envs: int = 8
    img_size: int = 48               # pixels per CSD side; stage 1 may change the default after profiling
    max_steps: int = 100             # truncation horizon (paper's eval cap is 100)
    terminate_radius: Optional[float] = 0.02  # terminate when all agents within this; None = never
    use_barriers: bool = True        # False -> barriers held at target, barrier arrays are still present
    autoreset: bool = True
    seed: Optional[int] = None
    reward_mode: str = "gate"        # "gate": |v_i - v_i*| per plunger; "dot": dot i's charge error (docs/interface.md)
    tunnel_coupling: bool = False    # QArray env: barrier-controlled broadening of inter-dot lines (docs/simulator.md)


@dataclass
class StepResult:
    obs: Dict[str, np.ndarray]
    reward: Dict[str, np.ndarray]    # {"plunger": (B, N), "barrier": (B, N-1)}, each in [0, 1]
    terminated: np.ndarray           # (B,) bool, converged at terminate_radius
    truncated: np.ndarray            # (B,) bool, hit max_steps without terminating
    info: Dict[str, np.ndarray]


class ArrayTuningEnv(Protocol):
    config: EnvConfig
    n_dots: int
    num_envs: int

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Reset all envs (new random devices, targets and start voltages); return obs."""

    def reset_done(self, mask: np.ndarray) -> Dict[str, np.ndarray]:
        """Reset and re-measure only envs where mask is True; others keep their last obs (no new
        measurement, no RNG use). Returns the full batched obs. Intended for autoreset=False."""

    def step(self, actions: Dict[str, np.ndarray]) -> StepResult:
        """actions: {"plunger": (B, N), "barrier": (B, N-1)} absolute normalized voltages in [-1, 1]
        (values outside are clipped; non-finite values or wrong shapes raise ValueError).
        One call = one measurement cycle of N-1 CSDs for every env. reset() must be called first."""

    def ground_truth(self) -> Dict[str, np.ndarray]:
        """Hidden simulator quantities for supervised labels / diagnostics only. NEVER policy input."""


# --------------------------------------------------------------------------- validation

def _resolve(template, B: int, N: int, H: int):
    sym = {"B": B, "N": N, "N-1": N - 1, "2N-1": 2 * N - 1, "H": H, "W": H}
    return tuple(sym[t] if isinstance(t, str) else t for t in template)


def check_obs(obs: Dict[str, np.ndarray], cfg: EnvConfig) -> None:
    B, N, H = cfg.num_envs, cfg.n_dots, cfg.img_size
    assert set(obs) == set(OBS_KEYS), f"obs keys {sorted(obs)} != {sorted(OBS_KEYS)}"
    for k, tmpl in OBS_KEYS.items():
        want = _resolve(tmpl, B, N, H)
        assert obs[k].shape == want, f"obs[{k}] shape {obs[k].shape} != {want}"
        assert obs[k].dtype == np.float32, f"obs[{k}] dtype {obs[k].dtype}"
        assert np.all(np.isfinite(obs[k])), f"obs[{k}] has non-finite values"
    for k in ("plunger_v", "barrier_v"):
        assert np.all(np.abs(obs[k]) <= 1.0 + 1e-6), f"obs[{k}] outside [-1, 1]"


def check_step(res: StepResult, cfg: EnvConfig) -> None:
    B, N = cfg.num_envs, cfg.n_dots
    check_obs(res.obs, cfg)
    assert res.reward["plunger"].shape == (B, N) and res.reward["barrier"].shape == (B, N - 1)
    for r in res.reward.values():
        assert r.dtype == np.float32 and np.all((r >= 0) & (r <= 1)), "rewards must be float32 in [0, 1]"
    for a in (res.terminated, res.truncated):
        assert a.shape == (B,) and a.dtype == np.bool_
    assert not np.any(res.terminated & res.truncated), "an env cannot be both terminated and truncated"
    assert set(INFO_KEYS) <= set(res.info), f"missing info keys {set(INFO_KEYS) - set(res.info)}"
    for k, tmpl in INFO_KEYS.items():
        want = _resolve(tmpl, B, N, 0)
        assert res.info[k].shape == want, f"info[{k}] shape {res.info[k].shape} != {want}"
    assert len(CONVERGENCE_RADII) == res.info["converged"].shape[1]
