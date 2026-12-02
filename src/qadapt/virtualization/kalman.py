"""Kalman filter over the unknown plunger cross-talk couplings (paper §3.2, App. A).

Latent state: every off-diagonal coupling ct[i, j] with |i - j| in {1, 2} (nearest and second
nearest), in simulator units. Couplings are static device parameters, so the dynamics are the
identity plus a small process noise q (the paper notes q trades robustness to drift for speed).
Each f_virt prediction observes one coupling directly (H = selector row) with measurement noise
R = the CNN's predicted variance [ours]. Because H selects single entries and q is diagonal, the
posterior covariance stays diagonal and the update reduces to per-entry information averaging:

    P <- P + q;   K = P / (P + R);   c <- c + K (y - c);   P <- (1 - K) P.

Prior [ours]: the mean and variance of the paper's sampling ranges converted to simulator units
(nearest U(0.3, 0.7), second nearest U(0.01, 0.3), both divided by a lever arm ~0.975).
"""

from __future__ import annotations

import numpy as np

PRIOR = {1: (0.5 / 0.975, (0.4 / 0.975) ** 2 / 12), 2: (0.155 / 0.975, (0.29 / 0.975) ** 2 / 12)}
UPPER = {1: 0.7 / 0.95, 2: 0.3 / 0.95}   # estimates used for Φ are clipped to [0, UPPER] [ours]


def _entries(n: int):
    """List of (i, j) couplings and a map (pair k, label l) -> entry index."""
    entries, index = [], {}
    for k in range(n - 1):
        for l, (i, j) in enumerate([(k, k + 1), (k + 1, k), (k + 2, k), (k - 1, k + 1)]):
            if 0 <= i < n and 0 <= j < n:
                if (i, j) not in entries:
                    entries.append((i, j))
                index[(k, l)] = entries.index((i, j))
    return entries, index


class CrosstalkKalman:
    def __init__(self, num_envs: int, n_dots: int, process_noise: float = 1e-6):
        self.B, self.n, self.q = num_envs, n_dots, process_noise
        self.entries, self._index = _entries(n_dots)
        self._ii = np.array([i for i, _ in self.entries])
        self._jj = np.array([j for _, j in self.entries])
        order = np.array([abs(i - j) for i, j in self.entries])
        self._prior_mean = np.array([PRIOR[o][0] for o in order])
        self._prior_var = np.array([PRIOR[o][1] for o in order])
        # physical bounds of the paper's sampling ranges in simulator units (coupling / lever arm)
        self._upper = np.array([UPPER[o] for o in order])
        # observation selector: obs_entry[k, l] = entry index or -1 (masked label)
        self._obs_entry = np.full((n_dots - 1, 4), -1)
        for (k, l), e in self._index.items():
            self._obs_entry[k, l] = e
        self.mean = np.tile(self._prior_mean, (num_envs, 1))
        self.var = np.tile(self._prior_var, (num_envs, 1))

    def reset(self, mask=None):
        rows = slice(None) if mask is None else np.flatnonzero(mask)
        self.mean[rows] = self._prior_mean
        self.var[rows] = self._prior_var

    def update(self, pred_mean: np.ndarray, pred_logvar: np.ndarray, rows=None) -> None:
        """pred_*: (len(rows), N-1, 4) f_virt outputs for each pair CSD of the given envs."""
        rows = np.arange(self.B) if rows is None else np.asarray(rows)
        self.var[rows] += self.q
        valid = self._obs_entry >= 0
        k_idx, l_idx = np.nonzero(valid)
        e_idx = self._obs_entry[k_idx, l_idx]
        y = pred_mean[:, k_idx, l_idx]                      # (R, n_obs); each entry observed once
        r = np.exp(pred_logvar[:, k_idx, l_idx])
        m, p = self.mean[rows][:, e_idx], self.var[rows][:, e_idx]
        gain = p / (p + r)
        self.mean[np.ix_(rows, e_idx)] = m + gain * (y - m)
        self.var[np.ix_(rows, e_idx)] = (1.0 - gain) * p

    def set_direct(self, pred_mean: np.ndarray, rows=None) -> None:
        """'w/o Kalman' ablation: overwrite the estimate with the latest CNN prediction."""
        rows = np.arange(self.B) if rows is None else np.asarray(rows)
        valid = self._obs_entry >= 0
        k_idx, l_idx = np.nonzero(valid)
        self.mean[np.ix_(rows, self._obs_entry[k_idx, l_idx])] = pred_mean[:, k_idx, l_idx]

    def phi(self) -> np.ndarray:
        """(B, N, N) estimated cross-talk matrix (unit diagonal, zero beyond second neighbours)."""
        out = np.tile(np.eye(self.n), (self.B, 1, 1))
        out[:, self._ii, self._jj] = np.clip(self.mean, 0.0, self._upper)
        return out

    def errors(self, true_crosstalk: np.ndarray) -> dict:
        """Absolute error and posterior std per entry, split by neighbour order. (B, ...) arrays."""
        err = np.abs(self.mean - true_crosstalk[:, self._ii, self._jj])
        nn = np.abs(self._ii - self._jj) == 1
        return {"abs_err_nn": err[:, nn], "abs_err_nnn": err[:, ~nn],
                "std_nn": np.sqrt(self.var[:, nn]), "std_nnn": np.sqrt(self.var[:, ~nn])}
