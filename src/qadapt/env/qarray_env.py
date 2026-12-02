"""QArray-backed quantum-dot array tuning environment (stage 1). See docs/simulator.md."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .base import BatchedTuningEnv
from .device import DotArray, Device, render_csds, sample_device
from .interface import EnvConfig

PLUNGER_RANGE = (80.0, 100.0)   # paper Table 3, simulator volts
BARRIER_RANGE = (20.0, 30.0)    # paper Table 3
TARGET_FRACTION = (0.15, 0.85)  # where the target sits inside each range [ours]; see docs/simulator.md


class QArrayEnv(BatchedTuningEnv):
    def __init__(self, config: EnvConfig):
        if DotArray is None:
            raise ImportError("qarray is required: pip install -e '.[sim]'")
        super().__init__(config)
        B, N = self.num_envs, self.n_dots
        self._dev: List[Device] = [None] * B
        self._model = [None] * B
        self._model_vb = np.full((B, N - 1), np.nan)   # barrier voltages the cached model was built for
        self._lo = np.zeros((B, 2 * N - 1))            # range lower ends (simulator volts)
        self._resp = np.zeros((B, N, 2 * N - 1))      # dot charge per simulator volt of each gate

    # ------------------------------------------------------------------ voltage conversion
    def _volts(self, idx: np.ndarray) -> np.ndarray:
        """Normalized voltages of rows idx -> simulator volts (plungers) / volts (barriers)."""
        return self._lo[idx] + (self._v[idx] + 1.0) / 2.0 * self._range[idx]

    # ------------------------------------------------------------------ hooks
    def _sample_devices(self, idx: np.ndarray) -> None:
        N, rng = self.n_dots, self._rng
        for b in idx:
            dev = sample_device(N, rng, sensor_asymmetry=self.config.tunnel_coupling)
            self._dev[b] = dev
            rng_p = rng.uniform(*PLUNGER_RANGE, N)
            rng_b = rng.uniform(*BARRIER_RANGE, N - 1)
            self._range[b] = np.concatenate([rng_p, rng_b])
            frac = rng.uniform(*TARGET_FRACTION, 2 * N - 1)
            target_volts = np.concatenate([dev.vp_target, dev.vb_target])
            self._lo[b] = target_volts - frac * self._range[b]
            self._target[b] = 2.0 * frac - 1.0
            self._v[b] = rng.uniform(-1.0, 1.0, 2 * N - 1)
            self._dscale[b] = 1.0  # simulator volts already absorb the lever arm (docs/simulator.md)
            # C_gd with plunger columns in simulator volts (unit diagonal), barrier columns in volts
            self._resp[b] = np.concatenate([dev.cgd[:, :N] * dev.scale[None, :], dev.cgd[:, N:]], axis=1)
            self._model_vb[b] = np.nan

    def _voltages_changed(self, idx: np.ndarray) -> None:
        N = self.n_dots
        vb = self._volts(idx)[:, N:]
        for row, b in enumerate(idx):
            if not np.array_equal(vb[row], self._model_vb[b]):
                self._model[b] = self._dev[b].model(vb[row])
                self._model_vb[b] = vb[row]

    def _dot_response(self) -> np.ndarray:
        return self._resp

    def _render(self, idx: np.ndarray) -> np.ndarray:
        N, H = self.n_dots, self.config.img_size
        volts = self._volts(idx)
        out = np.empty((len(idx), N - 1, H, H), np.float32)
        for row, b in enumerate(idx):
            out[row] = render_csds(self._dev[b], self._model[b], volts[row, :N], volts[row, N:],
                                   H, self._rng, tunnel_coupling=self.config.tunnel_coupling)
        return out

    def _extra_ground_truth(self) -> Dict[str, np.ndarray]:
        N = self.n_dots
        lever = np.array([np.diag(d.cgd[:, :N]) for d in self._dev])
        vb = np.array([self._volts(np.array([b]))[0, N:] for b in range(self.num_envs)])
        return {
            "crosstalk": np.array([d.crosstalk() for d in self._dev], np.float32),
            "plunger_lever_arm": lever.astype(np.float32),
            "cdd_nn": np.array([np.diag(d.cdd(v), 1) for d, v in zip(self._dev, vb)], np.float32),
        }
