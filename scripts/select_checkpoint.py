"""Pick the checkpoint to transfer, using VALIDATION data only (never test files).

Rule (same as the stage-5 phase-B selection): for each training seed, take the validation 5 %
convergence of the evaluation that produced best.pt (the best selection key), then choose the seed
with the median value; ties go to the lower seed id. Writes a manifest with the checkpoint SHA-256.

    python scripts/select_checkpoint.py --runs experiments/s5f-qadapt-n4-s{0,1,2} --out sel.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def best_validation(run: Path):
    best, best_row = -1.0, None
    for line in (run / "evals.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["convergence_rate"][1] + 1e-3 * r["score_curve"][-1]   # same key train scripts use for best.pt
        if key > best:
            best, best_row = key, r
    return best_row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs named ...-s<seed>")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cands = []
    for r in map(Path, args.runs):
        row = best_validation(r)
        seed = int(r.name.rsplit("-s", 1)[1])
        cands.append({"seed": seed, "run": str(r), "validation_5pct": row["convergence_rate"][1],
                      "validation_iteration": row.get("iteration"), "validation_seed": row["seed"],
                      "checkpoint": str(r / "best.pt"),
                      "checkpoint_sha256": hashlib.sha256((r / "best.pt").read_bytes()).hexdigest()})
    order = sorted(cands, key=lambda c: (c["validation_5pct"], c["seed"]))
    k = (len(order) - 1) // 2
    median_val = order[k]["validation_5pct"]
    chosen = min((c for c in cands if c["validation_5pct"] == median_val), key=lambda c: c["seed"])
    out = {"rule": "median validation 5% convergence across seeds; ties -> lower seed", "test_data_read": False,
           "candidates": cands, "selected": chosen}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"selected seed {chosen['seed']} ({chosen['checkpoint']}), validation 5% = {median_val:.3f}")


if __name__ == "__main__":
    main()
