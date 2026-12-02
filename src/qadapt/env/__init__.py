"""Quantum-dot array tuning environments. Use ``make_env`` rather than importing classes."""

from .interface import EnvConfig, StepResult, ArrayTuningEnv, OBS_KEYS, INFO_KEYS, check_obs, check_step
from .rewards import CONVERGENCE_RADII


def make_env(kind: str, config: EnvConfig | None = None) -> ArrayTuningEnv:
    """kind: "stub" (no physics, for trainer development) or "qarray" (QArray physics, docs/simulator.md)."""
    config = config or EnvConfig()
    if kind == "stub":
        from .stub import StubArrayEnv
        return StubArrayEnv(config)
    if kind == "qarray":
        from .qarray_env import QArrayEnv
        return QArrayEnv(config)
    raise ValueError(f"unknown env kind {kind!r}")


__all__ = ["make_env", "EnvConfig", "StepResult", "ArrayTuningEnv", "OBS_KEYS", "INFO_KEYS",
           "CONVERGENCE_RADII", "check_obs", "check_step"]
