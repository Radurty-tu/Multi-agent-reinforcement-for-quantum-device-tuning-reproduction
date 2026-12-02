"""Render example CSDs from the QArray environment (docs/figures/csd_examples.png)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qadapt.env.device import render_csds, sample_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--out", default="docs/figures/csd_examples.png")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    dev = sample_device(2, rng)
    cases = [
        ("at target (1,1)", 0, 0, 0),
        ("P0 −1.5 V", -1.5, 0, 0),
        ("P0 +1.5, P1 +1.5 V", 1.5, 1.5, 0),
        ("barrier −6 V (closed)", 0, 0, -6),
        ("barrier +4 V (open)", 0, 0, 4),
        ("far: +30 V on both", 30, 30, 0),
        ("very far: +60 V", 60, 60, 0),
        ("empty: −8 V on both", -8, -8, 0),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for ax, (title, d0, d1, db) in zip(axes.ravel(), cases):
        vb = dev.vb_target + db
        img = render_csds(dev, dev.model(vb), dev.vp_target + np.array([d0, d1]), vb,
                          args.img_size, rng)[0]
        h = dev.scan / 2
        ax.imshow(img, origin="lower", cmap="viridis", extent=[-h, h, -h, h], vmin=0, vmax=1.3)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("ΔP1 (sim V)", fontsize=8)
        ax.set_ylabel("ΔP0 (sim V)", fontsize=8)
    fig.suptitle(f"QArray env: 2-dot CSDs around the current voltages (seed {args.seed}, "
                 f"cross-talk {dev.crosstalk()[0, 1]:.2f}/{dev.crosstalk()[1, 0]:.2f}, "
                 f"peak width {dev.peak_width:.2f})")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
