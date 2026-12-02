"""Per-agent shaped reward and convergence helpers.

The paper fixes only three numbers (Table 3): plunger reward is 0.5 at distance 1.0
and 0 at distance 40.0; barrier reward is 0 at distance 6.0. Distances are in
"simulator volts" (one unit = one transition-line spacing), rescaled by each agent's
hidden lever arm. The functional form is OUR choice (see docs/paper_gaps.md):

    r(d) = clip(1 - log(1 + d/a) / log(1 + d_zero/a), 0, 1)

with ``a`` solved so that r(d_half) = 0.5 exactly. It is 1 at the target, continuous,
monotone, smooth on (0, d_zero) (kinks at 0 and d_zero), and keeps a useful gradient
both far from and close to the target.
For barriers the paper gives no half-reward distance; we reuse d_half = 1.0.
"""

from __future__ import annotations

import numpy as np

PLUNGER_D_HALF = 1.0
PLUNGER_D_ZERO = 40.0
BARRIER_D_HALF = 1.0
BARRIER_D_ZERO = 6.0

CONVERGENCE_RADII = (0.02, 0.05, 0.10)  # fraction of each agent's tuning range


def _scale_for(d_half: float, d_zero: float) -> float:
    # (1 + h/a)^2 = 1 + z/a  ->  a = h^2 / (z - 2h)
    if d_zero <= 2 * d_half:
        raise ValueError("need d_zero > 2 * d_half")
    return d_half**2 / (d_zero - 2 * d_half)


def shaped_reward(d: np.ndarray, d_half: float, d_zero: float) -> np.ndarray:
    """Reward in [0, 1] for non-negative distance(s) ``d`` (simulator volts)."""
    a = _scale_for(d_half, d_zero)
    d = np.abs(np.asarray(d, dtype=np.float64))
    r = 1.0 - np.log1p(d / a) / np.log1p(d_zero / a)
    return np.clip(r, 0.0, 1.0).astype(np.float32)


def plunger_reward(d: np.ndarray) -> np.ndarray:
    return shaped_reward(d, PLUNGER_D_HALF, PLUNGER_D_ZERO)


def barrier_reward(d: np.ndarray) -> np.ndarray:
    return shaped_reward(d, BARRIER_D_HALF, BARRIER_D_ZERO)


def converged(dist_frac: np.ndarray, radii=CONVERGENCE_RADII) -> np.ndarray:
    """dist_frac: (B, n_agents) |v - v*| / tuning range. Returns (B, len(radii)) bool:
    True where *all* agents are within the radius."""
    worst = np.max(np.abs(dist_frac), axis=-1)
    return worst[:, None] <= np.asarray(radii)[None, :]
