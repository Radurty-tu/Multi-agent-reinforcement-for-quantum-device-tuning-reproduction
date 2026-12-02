"""Validate the cross-talk estimator over episodes (analogue of paper Fig. 2a-c).

Devices are driven by a scripted trajectory that moves each gate a fraction of the way to its
target every step, plus noise. The trajectory uses the hidden target: it is a *diagnostic driver*
for the estimator only, not a tuning method. At each step we record, averaged over episodes:
the Kalman posterior error and std for nearest / second-nearest couplings, and the raw f_virt error.

Example:
    python scripts/eval_virtualization.py experiments/fvirt-h32-s0/fvirt.pt --n-dots 4 --episodes 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from qadapt.env import EnvConfig, make_env
from qadapt.evaluation import eval_seeds
from qadapt.virtualization.kalman import CrosstalkKalman
from qadapt.virtualization.wrapper import load_fvirt


@torch.no_grad()
def run(fvirt, n_dots, episodes, steps, img_size, frac, noise, seed, device):
    env = make_env("qarray", EnvConfig(n_dots=n_dots, num_envs=episodes, img_size=img_size,
                                       terminate_radius=None, autoreset=False, max_steps=steps,
                                       seed=eval_seeds(1, seed + 7)[0]))
    obs = env.reset()
    kf = CrosstalkKalman(episodes, n_dots)
    true = env.ground_truth()["crosstalk"].astype(float)
    target = env.ground_truth()["target_v"]
    rng = np.random.default_rng(seed)
    curves = {k: [] for k in ("kf_err_nn", "kf_err_nnn", "kf_std_nn", "kf_std_nnn",
                              "raw_err_nn", "raw_err_nnn", "dist")}

    def observe(o):
        x = torch.as_tensor(o["csd"].reshape(-1, 1, img_size, img_size), device=device)
        m, lv = fvirt(x)
        m = m.cpu().numpy().reshape(episodes, n_dots - 1, 4)
        lv = lv.cpu().numpy().reshape(episodes, n_dots - 1, 4)
        kf.update(m, lv)
        raw = CrosstalkKalman(episodes, n_dots)
        raw.set_direct(m)
        e, r = kf.errors(true), raw.errors(true)
        for key, val in (("kf_err_nn", e["abs_err_nn"]), ("kf_err_nnn", e["abs_err_nnn"]),
                         ("kf_std_nn", e["std_nn"]), ("kf_std_nnn", e["std_nnn"]),
                         ("raw_err_nn", r["abs_err_nn"]), ("raw_err_nnn", r["abs_err_nnn"])):
            curves[key].append(float(val.mean()))

    v = np.concatenate([obs["plunger_v"], obs["barrier_v"]], axis=1).astype(float)
    observe(obs)
    curves["dist"].append(float(np.abs(v - target).mean() / 2))
    for _ in range(steps):
        v = np.clip(v + frac * (target - v) + noise * rng.standard_normal(v.shape), -1, 1)
        obs = env.step({"plunger": v[:, :n_dots], "barrier": v[:, n_dots:]}).obs
        observe(obs)
        curves["dist"].append(float(np.abs(v - target).mean() / 2))
    prior = CrosstalkKalman(episodes, n_dots).errors(true)
    curves["prior_err_nn"] = float(prior["abs_err_nn"].mean())
    curves["prior_err_nnn"] = float(prior["abs_err_nnn"].mean())
    return curves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fvirt")
    ap.add_argument("--n-dots", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--frac", type=float, default=0.15, help="fraction of the way to target per step")
    ap.add_argument("--noise", type=float, default=0.01, help="normalized voltage noise per step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    state = torch.load(args.fvirt, map_location="cpu", weights_only=True)
    fvirt = load_fvirt(args.fvirt, device)
    c = run(fvirt, args.n_dots, args.episodes, args.steps, state["img_size"], args.frac, args.noise,
            args.seed, device)
    out = Path(args.fvirt).parent
    (out / f"estimator_curves_n{args.n_dots}.json").write_text(json.dumps({**vars(args), **c}, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for order, col in (("nn", "C0"), ("nnn", "C1")):
        ax[0].plot(c[f"kf_std_{order}"], c[f"kf_err_{order}"], "o-", ms=3, color=col,
                   label={"nn": "nearest", "nnn": "second nearest"}[order])
        ax[0].plot(c[f"kf_std_{order}"][0], c[f"kf_err_{order}"][0], "s", color=col, ms=8)
        t = np.arange(len(c["dist"]))
        ax[1].plot(t, c[f"kf_err_{order}"], color=col, label=f"Kalman, {order}")
        ax[1].plot(t, c[f"raw_err_{order}"], "--", color=col, label=f"raw f_virt, {order}")
        ax[1].axhline(c[f"prior_err_{order}"], color=col, lw=0.8, ls=":")
    ax[0].set_xlabel("posterior std"); ax[0].set_ylabel("mean |error|")
    ax[0].set_title("Kalman: error vs uncertainty (square = step 0)"); ax[0].legend()
    ax[1].set_xlabel("measurement cycle"); ax[1].set_ylabel("mean |error| (sim units)")
    ax[1].set_title("Cross-talk estimate error (dotted: prior)"); ax[1].legend(fontsize=8)
    ax[2].plot(c["dist"]); ax[2].set_xlabel("measurement cycle"); ax[2].set_ylabel("mean dist_frac")
    ax[2].set_title("Scripted driver: distance to target")
    fig.suptitle(f"{args.n_dots} dots, {args.episodes} episodes")
    fig.tight_layout()
    fig.savefig(out / f"estimator_curves_n{args.n_dots}.png", dpi=110)
    print(f"step 0 -> {args.steps}: KF nn err {c['kf_err_nn'][0]:.4f} -> {c['kf_err_nn'][-1]:.4f} "
          f"(prior {c['prior_err_nn']:.4f}, raw final {c['raw_err_nn'][-1]:.4f}); "
          f"nnn {c['kf_err_nnn'][0]:.4f} -> {c['kf_err_nnn'][-1]:.4f} (prior {c['prior_err_nnn']:.4f})")


if __name__ == "__main__":
    main()
