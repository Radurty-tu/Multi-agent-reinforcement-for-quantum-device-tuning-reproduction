"""Virtual-gate action wrapper: same contract as the env it wraps (docs/interface.md).

Each plunger agent still observes its physical voltage and outputs an absolute normalized voltage
â_i. We read that as the agent's intended change for *its own dot*, Δu_i = â_i − v_i, and apply
the cross-talk-compensated physical move Δv = Φ⁻¹ Δu (paper §3.2: Δv_p = Φ_t⁻¹ Δu_p). [ours: the
delta reading keeps observations and action semantics identical to the unvirtualized env, so the
same policy architecture is used with and without virtualization.]

Φ is estimated online from the pair CSDs by f_virt + Kalman filter and expressed in normalized
units: Φ_norm = D⁻¹ Φ D with D = diag(plunger tuning ranges). Barriers are not virtualized
(as in the paper). Modes:
  "kalman"   QADAPT: f_virt + Kalman filter
  "cnn"      ablation "w/o Kalman filter": latest f_virt estimate only
  "oracle"   true cross-talk from the simulator (upper bound; uses hidden information)
  "identity" Φ = I (no virtualization; must reproduce the plain env exactly)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from ..env.interface import StepResult
from .kalman import CrosstalkKalman
from .model import FVirt

MODES = ("kalman", "cnn", "oracle", "identity")
MAX_CONDITION = 1e4    # [ours] only numerically degenerate estimates; worst true device seen ~570 (tests)


def load_fvirt(path, device: str = "cpu") -> FVirt:
    state = torch.load(path, map_location=device, weights_only=True)
    model = FVirt().to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


class VirtualizedEnv:
    def __init__(self, env, mode: str = "kalman", fvirt: Optional[FVirt] = None, device: str = "cpu",
                 process_noise: float = 1e-6):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode in ("kalman", "cnn") and fvirt is None:
            raise ValueError(f"mode {mode!r} needs an f_virt model")
        self.env, self.mode, self.fvirt, self.device = env, mode, fvirt, device
        self.config, self.n_dots, self.num_envs = env.config, env.n_dots, env.num_envs
        self.kf = CrosstalkKalman(env.num_envs, env.n_dots, process_noise)
        self._obs = None

    # ------------------------------------------------------------------ estimation
    @torch.no_grad()
    def _observe(self, csd: np.ndarray, rows: np.ndarray) -> None:
        if self.mode not in ("kalman", "cnn") or len(rows) == 0:
            return
        x = torch.as_tensor(csd[rows].reshape(-1, 1, *csd.shape[-2:]), device=self.device)
        mean, logvar = self.fvirt(x)
        shape = (len(rows), self.n_dots - 1, 4)
        mean = mean.cpu().numpy().reshape(shape)
        logvar = logvar.cpu().numpy().reshape(shape)
        if self.mode == "kalman":
            self.kf.update(mean, logvar, rows)
        else:
            self.kf.set_direct(mean, rows)

    def phi(self) -> np.ndarray:
        """(B, N, N) cross-talk estimate in simulator units, as used for the next action."""
        if self.mode == "identity":
            return np.tile(np.eye(self.n_dots), (self.num_envs, 1, 1))
        if self.mode == "oracle":
            return self.env.ground_truth()["crosstalk"].astype(np.float64)
        return self.kf.phi()

    # ------------------------------------------------------------------ contract
    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        obs = self.env.reset(seed=seed)
        self.kf.reset()
        self._observe(obs["csd"], np.arange(self.num_envs))
        self._obs = obs
        return obs

    def reset_done(self, mask: np.ndarray) -> Dict[str, np.ndarray]:
        obs = self.env.reset_done(mask)
        rows = np.flatnonzero(np.asarray(mask, dtype=bool))
        self.kf.reset(mask)
        self._observe(obs["csd"], rows)
        self._obs = obs
        return obs

    def step(self, actions: Dict[str, np.ndarray]) -> StepResult:
        if self._obs is None:
            raise RuntimeError("call reset() before step()")
        N = self.n_dots
        a_p = np.asarray(actions["plunger"], dtype=np.float64)
        if a_p.shape != (self.num_envs, N) or not np.all(np.isfinite(a_p)):
            raise ValueError("plunger actions must be finite with shape (B, N)")
        v = self._obs["plunger_v"].astype(np.float64)
        rng = self.env.gate_ranges()[:, :N].astype(np.float64)
        phi_n = self.phi() * rng[:, None, :] / rng[:, :, None]          # D^-1 Φ D
        # Guard: an ill-conditioned estimate would produce huge compensating moves (or a singular
        # solve). Such envs fall back to Φ = I for this step and are counted in info.
        cond = np.linalg.cond(phi_n)
        fallback = ~np.isfinite(cond) | (cond > MAX_CONDITION)
        phi_n[fallback] = np.eye(N)
        du = np.clip(a_p, -1.0, 1.0) - v
        dv = np.linalg.solve(phi_n, du[..., None])[..., 0]
        phys = {"plunger": np.clip(v + dv, -1.0, 1.0), "barrier": actions["barrier"]}

        res = self.env.step(phys)
        done = res.terminated | res.truncated
        rows = np.arange(self.num_envs)
        if self.config.autoreset and done.any():
            self.kf.reset(done)                     # done slots now hold new devices
        if self.mode in ("kalman", "cnn", "oracle"):
            err = np.full(self.num_envs, np.nan, np.float32)
            keep = ~done if self.config.autoreset else np.ones(self.num_envs, bool)
            self._observe(res.obs["csd"], rows)     # every env acquired a new measurement cycle
            if keep.any():
                true = self.env.ground_truth()["crosstalk"][keep]
                est = self.phi()[keep]
                off = ~np.eye(N, dtype=bool) & (np.abs(np.subtract.outer(np.arange(N), np.arange(N))) <= 2)
                err[keep] = np.abs(est - true)[:, off].mean(axis=1)
            res.info["virt_abs_err"] = err
            if self.mode == "kalman":
                std = np.sqrt(self.kf.var).mean(axis=1).astype(np.float32)
                std[~keep] = np.nan
                res.info["virt_post_std"] = std
        res.info["virt_clipped"] = np.any(np.abs(v + dv) > 1.0, axis=1)
        res.info["virt_fallback"] = fallback
        self._obs = res.obs
        return res

    def gate_ranges(self) -> np.ndarray:
        return self.env.gate_ranges()

    def ground_truth(self) -> Dict[str, np.ndarray]:
        return self.env.ground_truth()
