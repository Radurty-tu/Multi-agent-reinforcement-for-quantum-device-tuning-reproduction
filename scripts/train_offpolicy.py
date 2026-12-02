"""Train MADDPG or FACMAC (paper Table 1 off-policy baselines). See src/qadapt/offpolicy/marl.py.

Example:
    python scripts/train_offpolicy.py --algo maddpg --n-dots 4 --no-barriers --reward-mode dot \
        --env-steps 100000 --run-id s5d-maddpg-n4-s0

Writes the same files as scripts/train.py (config.json, metrics.jsonl, evals.jsonl, best.pt,
last.pt), so scripts/evaluate.py and scripts/aggregate_results.py work unchanged.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from qadapt.env import EnvConfig, make_env
from qadapt.evaluation import evaluate_policy, format_summary
from qadapt.offpolicy import OffPolicyConfig, OffPolicyTrainer

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", default="maddpg", choices=["maddpg", "facmac"])
    ap.add_argument("--env", default="qarray", choices=["stub", "qarray"])
    ap.add_argument("--n-dots", type=int, default=4)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--terminate-radius", type=float, default=0.02)
    ap.add_argument("--no-barriers", action="store_true")
    ap.add_argument("--reward-mode", default="gate", choices=["gate", "dot"])
    ap.add_argument("--tunnel-coupling", action="store_true")
    ap.add_argument("--env-steps", type=int, default=64_000, help="total environment steps (all envs); 64k = PPO budget")
    ap.add_argument("--buffer-size", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--updates-per-step", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=6_400, help="environment steps between validations (10 points)")
    ap.add_argument("--eval-trials", type=int, default=32)
    ap.add_argument("--validation-seed", type=int, default=7)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", default=str(REPO / "experiments"))
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    run_dir = Path(args.out) / args.run_id
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; choose a new --run-id")
    run_dir.mkdir(parents=True)
    use_barriers = not args.no_barriers
    env_cfg = EnvConfig(n_dots=args.n_dots, num_envs=args.num_envs, img_size=args.img_size,
                        max_steps=args.max_steps, terminate_radius=args.terminate_radius,
                        use_barriers=use_barriers, seed=args.seed, reward_mode=args.reward_mode,
                        tunnel_coupling=args.tunnel_coupling)
    cfg = OffPolicyConfig(algo=args.algo, buffer_size=args.buffer_size, batch_size=args.batch_size,
                          updates_per_step=args.updates_per_step, device=device, seed=args.seed)
    trainer = OffPolicyTrainer(make_env(args.env, env_cfg), cfg)
    meta = {"args": {**vars(args), "img_size": args.img_size}, "device": device, "env_config": vars(env_cfg),
            "offpolicy_config": vars(cfg), "python": platform.python_version(), "torch": torch.__version__,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))

    best, next_eval, t0, it = -1.0, args.eval_every, time.time(), 0
    window = []
    while trainer.env_steps < args.env_steps:
        it += 1
        mean_r, episodes, stats = trainer.train_step()
        window.append((mean_r, stats))
        if it % 25 == 0:
            st = [s for _, ss in window for s in ss]
            line = {"iteration": it, "env_steps": trainer.env_steps, "wall_s": round(time.time() - t0, 1),
                    "mean_reward": float(np.mean([m for m, _ in window])),
                    **({k: float(np.mean([s[k] for s in st])) for k in st[0]} if st else {})}
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            window = []
        if trainer.env_steps >= next_eval or trainer.env_steps >= args.env_steps:
            next_eval += args.eval_every
            res = evaluate_policy(lambda o: trainer.act(o, deterministic=True), env_kind=args.env,
                                  n_dots=args.n_dots, trials=args.eval_trials, img_size=args.img_size,
                                  use_barriers=use_barriers, seed=args.validation_seed,
                                  reward_mode=args.reward_mode, tunnel_coupling=args.tunnel_coupling)
            res["iteration"] = trainer.env_steps
            with open(run_dir / "evals.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"env steps {trainer.env_steps}: " + format_summary(res), flush=True)
            key = res["convergence_rate"][1] + 1e-3 * res["score_curve"][-1]
            if key > best:
                best = key
                trainer.save(run_dir / "best.pt")
    trainer.save(run_dir / "last.pt")


if __name__ == "__main__":
    main()
