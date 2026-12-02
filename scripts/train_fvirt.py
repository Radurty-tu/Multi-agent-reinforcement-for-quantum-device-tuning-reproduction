"""Train the virtualization CNN f_virt on simulator CSDs with ground-truth cross-talk labels.

Example:
    python scripts/train_fvirt.py --img-size 32 --out experiments/fvirt-h32

Writes <out>/fvirt.pt (git-ignored), <out>/config.json and <out>/metrics.json (MAE by label and by
distance from target, calibration).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from qadapt.virtualization.data import LABEL_NAMES, generate
from qadapt.virtualization.model import evaluate_fvirt, predict, train_fvirt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img-size", type=int, default=48)
    ap.add_argument("--train-devices", type=int, default=8000)
    ap.add_argument("--val-devices", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tunnel-coupling", action="store_true", help="full-gate simulator variant (docs/simulator.md)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    t0 = time.time()
    # disjoint device seeds: train uses seed, validation seed + 10_000; env RL seeds are separate RNG streams
    train = generate(args.train_devices, img_size=args.img_size, seed=args.seed, tunnel_coupling=args.tunnel_coupling)
    val = generate(args.val_devices, img_size=args.img_size, seed=args.seed + 10_000,
                   tunnel_coupling=args.tunnel_coupling)
    t_data = time.time() - t0
    print(f"data: {len(train['X'])} train / {len(val['X'])} val CSDs in {t_data:.0f}s", flush=True)

    model = train_fvirt(train, val, epochs=args.epochs, device=device, seed=args.seed)
    torch.save({"state_dict": model.state_dict(), "img_size": args.img_size}, out / "fvirt.pt")

    m = evaluate_fvirt(model, val, device=device)
    mean, logvar = predict(model, val["X"], device)
    err = np.abs(mean - val["Y"])
    bins = [0, 2, 5, 10, 20, 30, 50, 1e9]
    by_dist = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (val["pair_dist"] >= lo) & (val["pair_dist"] < hi)
        row = {"dist_lo": lo, "dist_hi": hi, "n": int(sel.sum())}
        for j, name in enumerate(LABEL_NAMES):
            mk = sel & val["mask"][:, j]
            row[name] = {"mae": float(err[mk, j].mean()) if mk.any() else None,
                         "pred_std": float(np.exp(0.5 * logvar[mk, j]).mean()) if mk.any() else None}
        by_dist.append(row)
    metrics = {"labels": LABEL_NAMES, "val_near20": m, "by_distance": by_dist,
               "data_seconds": t_data, "total_seconds": time.time() - t0}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps({**vars(args), "device": device}, indent=2))
    print("near-target MAE (val):", dict(zip(LABEL_NAMES, np.round(m["mae"], 4))))
    print("predict-the-mean MAE:  ", dict(zip(LABEL_NAMES, np.round(m["prior_mae"], 4))))
    print(f"calibration z-std {m['z_std']:.2f} (1.0 = calibrated)")


if __name__ == "__main__":
    main()
