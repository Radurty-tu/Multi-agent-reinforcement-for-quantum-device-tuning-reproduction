"""Aggregate stage-5 runs into tables and figures.

Run folders are grouped by variant: run-id "<prefix>-<variant>-n<N>-s<seed>". Test results are the
evaluate.py lines with --trials 100 on the test seed (default 23), i.e. devices disjoint from the
validation devices used to pick best.pt.

Example:
    python scripts/aggregate_results.py --prefix s5a --out docs/results_phase_a.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUN_RE = re.compile(r"^(?P<prefix>[^-]+)-(?P<variant>.+)-n(?P<n>\d+)-s(?P<seed>\d+)$")


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def test_results(run: Path, ckpt: str, test_seed: int, trials: int):
    rows = [r for r in load_jsonl(run / f"eval_{ckpt}.jsonl")
            if r.get("seed") == test_seed and r.get("trials") == trials]
    by_n = {}
    for r in rows:              # keep the last evaluation per array size
        by_n[r["n_dots"]] = r
    return by_n



def validation_env_steps(run: Path, evaluations):
    """Use a common acquisition budget: PPO logs iterations, other agents log env steps."""
    config = json.loads((run / "config.json").read_text())
    if "ppo_config" in config:
        args = config["args"]
        factor = args["rollout_steps"] * args["num_envs"]
    else:
        factor = 1
    return [row["iteration"] * factor for row in evaluations]


def fmt(vals, pct=True):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    a = np.asarray(vals, float) * (100 if pct else 1)
    if len(a) == 1:             # one seed: no spread to report
        return f"{a[0]:.1f}"
    return f"{a.mean():.1f} ± {a.std():.1f}"   # population std over seeds (descriptive only)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--experiments", default=str(REPO / "experiments"))
    ap.add_argument("--test-seed", type=int, default=23)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--floor", default=None, help="eval_center.jsonl for the centre floor on test devices")
    ap.add_argument("--out", required=True, help="markdown file; figures go next to it in figures/")
    args = ap.parse_args()

    runs = defaultdict(list)
    for d in sorted(Path(args.experiments).iterdir()):
        m = RUN_RE.match(d.name)
        if m and m["prefix"] == args.prefix and (d / "config.json").exists():
            runs[(m["variant"], int(m["n"]))].append((int(m["seed"]), d))
    if not runs:
        raise SystemExit(f"no runs with prefix {args.prefix!r}")

    out = Path(args.out)
    figdir = out.parent / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Results: {args.prefix}", "",
             f"Test: {args.trials} devices from `eval_seeds(seed={args.test_seed})` (disjoint from the "
             f"validation devices used to select `best.pt`); checkpoint reported: `{args.ckpt}.pt`. "
             "Mean ± population std over training seeds (descriptive; one-seed rows show no spread); "
             "convergence = all agents within the radius at some step of a 100-step episode.", ""]

    # ---------------------------------------------------------------- main table (trained size)
    lines += ["| variant | trained on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @2 % | steps @5 % | steps @10 % | final score |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    zero_shot = defaultdict(dict)
    curves = {}
    per_seed = []               # lightweight raw summary (no paths, no curves) committed next to the table
    for (variant, n), seeds in sorted(runs.items()):
        res = []
        for seed, d in sorted(seeds):
            t = test_results(d, args.ckpt, args.test_seed, args.trials)
            if n in t:
                res.append(t[n])
            for m_dots, r in t.items():
                zero_shot[(variant, n)].setdefault(m_dots, []).append(r)
                per_seed.append({"variant": variant, "trained_n_dots": n, "train_seed": seed, "checkpoint": args.ckpt,
                                 "eval_n_dots": m_dots, "test_seed": args.test_seed, "trials": args.trials,
                                 "convergence_rate": r["convergence_rate"],
                                 "mean_steps_converged": r["mean_steps_converged"],
                                 "final_score": r["score_curve"][-1]})
        if not res:
            lines.append(f"| {variant} | {n} dots | {len(seeds)} | (no test results: run diverged or incomplete) | | | | | | |")
            continue
        conv = np.array([r["convergence_rate"] for r in res])
        steps = [[r["mean_steps_converged"][j] for r in res] for j in range(3)]
        lines.append(f"| {variant} | {n} dots | {len(res)} | " + " | ".join(fmt(conv[:, j]) for j in range(3)) + " | "
                     + " | ".join(fmt(steps[j], pct=False) for j in range(3)) + " | "
                     + f"{np.mean([r['score_curve'][-1] for r in res]):.3f} |")
        curves[(variant, n)] = (np.asarray(res[0].get("csd_curve") or np.arange(1, 101) * (n - 1)),
                                np.mean([r["best_joint_dist_curve"] for r in res], axis=0))

    if args.floor:
        for r in load_jsonl(Path(args.floor)):
            if r.get("seed") == args.test_seed and r.get("trials") == args.trials:
                lines.append(f"| centre floor | {r['n_dots']} dots | – | "
                             + " | ".join(f"{100 * c:.1f}" for c in r["convergence_rate"]) + " | – | – | – | "
                             + f"{r['score_curve'][-1]:.3f} |")
                curves[("centre floor", r["n_dots"])] = (
                    np.asarray(r.get("csd_curve") or np.arange(1, 101) * (r["n_dots"] - 1)),
                    np.asarray(r["best_joint_dist_curve"]))

    # ---------------------------------------------------------------- zero-shot table
    zs_rows = [(k, m, v) for k, d in zero_shot.items() for m, v in sorted(d.items()) if m != k[1]]
    if zs_rows:
        lines += ["", "## Zero-shot to other array sizes", "",
                  "| variant | trained on | evaluated on | seeds | conv. 2 % | conv. 5 % | conv. 10 % | steps @5 % |",
                  "|---|---|---|---|---|---|---|---|"]
        for (variant, n), m, rs in sorted(zs_rows):
            conv = np.array([r["convergence_rate"] for r in rs])
            lines.append(f"| {variant} | {n} | {m} | {len(rs)} | " + " | ".join(fmt(conv[:, j]) for j in range(3))
                         + f" | {fmt([r['mean_steps_converged'][1] for r in rs], pct=False)} |")

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = sorted({v for v, _ in curves} | {v for v, _ in runs})   # one colour per variant in both panels
    color = {v: f"C{i % 10}" for i, v in enumerate(names)}
    for (variant, n), (csd, c) in sorted(curves.items()):
        ax[0].plot(csd, c, label=f"{variant} ({n} dots)", color=color[variant])
    ax[0].set_xlabel("CSD acquisitions"); ax[0].set_ylabel("best simultaneous mean distance (frac. of range)")
    ax[0].set_yscale("log"); ax[0].set_title("Test devices: best joint distance vs measurements")
    ax[0].legend(fontsize=7)
    for (variant, n), seeds in sorted(runs.items()):
        its, vals = None, []
        for _, d in seeds:
            ev = load_jsonl(d / "evals.jsonl")
            if ev:
                its = validation_env_steps(d, ev)
                vals.append([e["convergence_rate"][1] for e in ev])
        if vals:
            L = min(map(len, vals))
            v = np.array([x[:L] for x in vals]) * 100
            ax[1].plot(its[:L], v.mean(0), label=f"{variant} ({n})", color=color[variant])
            ax[1].fill_between(its[:L], v.min(0), v.max(0), alpha=0.15, color=color[variant])
    ax[1].set_xlabel("training environment steps"); ax[1].set_ylabel("validation convergence @5 % (%)")
    ax[1].set_title("Training: validation devices (band = min–max over seeds)"); ax[1].legend(fontsize=7)
    fig.tight_layout()
    suffix = "" if args.ckpt == "best" else f"_{args.ckpt}"
    fig_path = figdir / f"{args.prefix}{suffix}_curves.png"
    fig.savefig(fig_path, dpi=110)
    lines += ["", f"![curves](figures/{fig_path.name})", ""]
    lines.insert(4, f"Per-seed raw summary: [{out.with_suffix('.json').name}]({out.with_suffix('.json').name}).")
    lines.insert(5, "")
    out.with_suffix(".json").write_text(json.dumps(per_seed, indent=1) + "\n")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
