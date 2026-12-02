"""Stub environment: exact interface, no physics.

Purpose: let the trainer and baselines be built and debugged before the QArray env exists.
It is *learnable*: each pair CSD contains a Gaussian blob whose position encodes the
(target - current) offset of the two plungers, plus a faint horizontal line encoding the
barrier offset. A correct PPO implementation should drive the stub to convergence quickly;
a broken one will not. No cross-talk, no noise model, no device physics.
"""

from __future__ import annotations

import numpy as np

from .base import BatchedTuningEnv
from .interface import EnvConfig


class StubArrayEnv(BatchedTuningEnv):
    def __init__(self, config: EnvConfig):
        super().__init__(config)
        g = np.linspace(-1.0, 1.0, config.img_size)
        self._grid_r, self._grid_c = np.meshgrid(g, g, indexing="ij")

    def _sample_devices(self, idx: np.ndarray) -> None:
        N, n, A = self.n_dots, len(idx), 2 * self.n_dots - 1
        rng = self._rng
        self._range[idx, :N] = rng.uniform(80.0, 100.0, (n, N))
        self._range[idx, N:] = rng.uniform(20.0, 30.0, (n, N - 1))
        self._dscale[idx] = rng.uniform(0.95, 1.0, (n, A))  # stands in for the hidden lever arm
        self._target[idx] = rng.uniform(-0.6, 0.6, (n, A))
        self._v[idx] = rng.uniform(-1.0, 1.0, (n, A))

    def _render(self, idx: np.ndarray) -> np.ndarray:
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
        return csd
