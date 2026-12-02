"""f_virt: CNN that reads one pair CSD and predicts cross-talk couplings with an uncertainty.

Outputs a Gaussian (mean, log-variance) per label (see data.py). The predicted variance is used
directly as the Kalman measurement noise R_t [ours: the paper does not specify R_t]. This makes
pure-noise scans (far from target) automatically uninformative.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import N_LABELS

IMG_SHIFT, IMG_SCALE = 0.65, 0.35   # fixed affine normalization (docs/interface.md)
LOGVAR_BOUNDS = (-9.0, 1.0)


class FVirt(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * w, 2 * w, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
            nn.Linear(16 * w, 128), nn.GELU(),
            nn.Linear(128, 2 * N_LABELS),
        )

    def forward(self, x: torch.Tensor):
        """x: (B, 1, H, W) raw CSDs. Returns mean, logvar, each (B, 4)."""
        out = self.net((x - IMG_SHIFT) / IMG_SCALE)
        mean, logvar = out.chunk(2, dim=-1)
        return mean, logvar.clamp(*LOGVAR_BOUNDS)


def gaussian_nll(mean, logvar, y, mask):
    nll = 0.5 * (logvar + (y - mean) ** 2 / logvar.exp())
    return (nll * mask).sum() / mask.sum().clamp_min(1)


def train_fvirt(train: dict, val: dict, *, epochs: int = 20, batch_size: int = 256, lr: float = 1e-3,
                device: str = "cpu", seed: int = 0, log=print) -> FVirt:
    torch.manual_seed(seed)
    model = FVirt().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t = {k: torch.as_tensor(v, device=device) for k, v in train.items() if k in ("X", "Y", "mask")}
    t["mask"] = t["mask"].float()
    n = len(t["X"])
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            mean, logvar = model(t["X"][idx])
            # warm-up: fit the mean with MSE first, then switch to full NLL (stabilizes variance learning)
            if ep <= 2:
                loss = (((mean - t["Y"][idx]) ** 2) * t["mask"][idx]).sum() / t["mask"][idx].sum()
            else:
                loss = gaussian_nll(mean, logvar, t["Y"][idx], t["mask"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        m = evaluate_fvirt(model, val, device=device)
        log(f"epoch {ep:3d}  train loss {tot / n:+.4f}  val MAE nn {m['mae'][0]:.4f}/{m['mae'][1]:.4f} "
            f"nnn {m['mae'][2]:.4f}/{m['mae'][3]:.4f}  z-std {m['z_std']:.2f}")
    return model


@torch.no_grad()
def predict(model: FVirt, X: np.ndarray, device: str = "cpu", batch_size: int = 1024):
    model.eval()
    means, logvars = [], []
    for i in range(0, len(X), batch_size):
        m, lv = model(torch.as_tensor(X[i:i + batch_size], device=device))
        means.append(m.cpu().numpy())
        logvars.append(lv.cpu().numpy())
    return np.concatenate(means), np.concatenate(logvars)


def evaluate_fvirt(model: FVirt, data: dict, device: str = "cpu", near: float = 20.0) -> dict:
    """MAE per label (masked), on scans within ``near`` sim volts of target, plus calibration."""
    mean, logvar = predict(model, data["X"], device)
    err = np.abs(mean - data["Y"])
    sel = data["pair_dist"] <= near
    mask = data["mask"] & sel[:, None]
    mae = [float(err[mask[:, j], j].mean()) if mask[:, j].any() else float("nan") for j in range(N_LABELS)]
    z = (mean - data["Y"]) / np.exp(0.5 * logvar)
    z_std = float(z[data["mask"]].std())
    prior = [float(np.abs(data["Y"][mask[:, j], j] - data["Y"][mask[:, j], j].mean()).mean())
             if mask[:, j].any() else float("nan") for j in range(N_LABELS)]
    return {"mae": mae, "prior_mae": prior, "z_std": z_std}
