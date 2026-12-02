"""Observability probe: what can a CNN read from ONE 2-dot pair CSD near target?

Trains a small supervised CNN to predict the barrier offset, both dots' charge errors and both
plunger gate offsets, and reports R^2 on held-out devices. Used to diagnose full-gate learning.
    python scripts/probe_observability.py            # with tunnel coupling + asymmetric sensor
    python scripts/probe_observability.py --plain    # base simulator
"""
import argparse
import time, numpy as np, torch
from torch import nn
from qadapt.env.device import render_csds, sample_device
ap = argparse.ArgumentParser(); ap.add_argument('--plain', action='store_true'); args = ap.parse_args()
FULL = not args.plain
rng = np.random.default_rng(0)
def gen(n, H=32):
    X, Y = [], []
    for _ in range(n):
        d = sample_device(2, rng, sensor_asymmetry=FULL)
        dvp = rng.uniform(-3, 3, 2); dvb = rng.uniform(-8, 8, 1)
        vp, vb = d.vp_target + dvp, d.vb_target + dvb
        img = render_csds(d, d.model(vb), vp, vb, H, rng, tunnel_coupling=FULL)[0]
        R = np.concatenate([d.cgd[:, :2] * d.scale[None], d.cgd[:, 2:]], 1)
        e = R @ np.concatenate([dvp, dvb])
        X.append(img); Y.append([dvb[0], e[0], e[1], dvp[0], dvp[1]])
    return np.array(X, np.float32)[:, None], np.array(Y, np.float32)
t = time.time(); Xtr, Ytr = gen(16000); Xva, Yva = gen(2000); print(f"data {time.time()-t:.0f}s")
dev = "cuda" if torch.cuda.is_available() else "cpu"
mu, sd = Ytr.mean(0), Ytr.std(0)
net = nn.Sequential(nn.Conv2d(1,32,5,2,2), nn.GELU(), nn.Conv2d(32,64,3,2,1), nn.GELU(), nn.Conv2d(64,64,3,2,1), nn.GELU(),
                    nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256,128), nn.GELU(), nn.Linear(128,5)).to(dev)
opt = torch.optim.AdamW(net.parameters(), 1e-3)
X = torch.tensor((Xtr-.65)/.35, device=dev); Y = torch.tensor((Ytr-mu)/sd, device=dev)
Xv = torch.tensor((Xva-.65)/.35, device=dev)
for ep in range(25):
    perm = torch.randperm(len(X), device=dev)
    for i in range(0, len(X), 256):
        idx = perm[i:i+256]; loss = ((net(X[idx]) - Y[idx])**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): P = net(Xv).cpu().numpy()*sd + mu
r2 = 1 - ((P-Yva)**2).mean(0) / Yva.var(0)
for name, v in zip(["barrier offset (V)", "dot0 charge err", "dot1 charge err", "P0 gate offset", "P1 gate offset"], r2):
    print(f"R^2 {name:20s} {v:.3f}")
