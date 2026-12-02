"""Train shared-parameter PPO (QADAPT without virtualization = IPPO) or the single-agent control.

Example:
    python scripts/train.py --env qarray --n-dots 2 --no-barriers --iterations 200 --run-id ippo-n2

Writes experiments/<run-id>/: config.json, metrics.jsonl (one line per iteration),
evals.jsonl, last.pt and best.pt (checkpoints are git-ignored).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from qadapt.env import EnvConfig, make_env
from qadapt.evaluation import evaluate_policy, format_summary
from qadapt.rl import PPOConfig, PPOTrainer
from qadapt.virtualization.wrapper import MODES, VirtualizedEnv, load_fvirt

REPO = Path(__file__).resolve().parents[1]


def git_state() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def episode_stats(episodes: list) -> dict:
    if not episodes:
        return {"episodes": 0}
    conv = np.array([e["converged"] for e in episodes], dtype=bool)
    return {
        "episodes": len(episodes),
        "train_converged": conv.mean(axis=0).tolist(),
        "train_episode_len": float(np.mean([e["episode_step"] for e in episodes])),
        "train_final_dist": float(np.mean([np.mean(e["dist_frac"]) for e in episodes])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="qarray", choices=["stub", "qarray"])
    ap.add_argument("--n-dots", type=int, default=2)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--img-size", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=100, help="training episode horizon")
    ap.add_argument("--terminate-radius", type=float, default=0.02)
    ap.add_argument("--no-barriers", action="store_true", help="hold barriers at target (plungers only)")
    ap.add_argument("--tunnel-coupling", action="store_true",
                    help="QArray: barrier-controlled tunnel broadening + asymmetric sensor (docs/simulator.md)")
    ap.add_argument("--reward-mode", default="gate", choices=["gate", "dot"],
                    help="plunger reward distance: own gate error, or dot charge error (docs/interface.md)")
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--gae-lambda", type=float, default=0.0)
    ap.add_argument("--recurrent", action="store_true", help="LSTM policy with sequence-aware PPO")
    ap.add_argument("--encoder", choices=["base", "nature", "transformer"], default="base")
    ap.add_argument("--critic", choices=["local", "centralized"], default="local")
    ap.add_argument("--mode", default="shared", choices=["shared", "single"])
    ap.add_argument("--virt", default="none", choices=["none", *MODES],
                    help="virtual-gate wrapper: kalman = QADAPT, cnn = w/o Kalman, none = IPPO")
    ap.add_argument("--fvirt", default=None, help="f_virt checkpoint (needed for --virt kalman/cnn)")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--update-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-trials", type=int, default=32)
    ap.add_argument("--validation-seed", type=int, default=7,
                    help="eval_seeds(seed) block for checkpoint selection; same for every training seed")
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
                        autoreset=args.gamma == 0 and not args.recurrent,
                        tunnel_coupling=args.tunnel_coupling)
    ppo_cfg = PPOConfig(rollout_steps=args.rollout_steps, minibatch_size=args.minibatch_size,
                        update_epochs=args.update_epochs, learning_rate=args.lr, mode=args.mode,
                        device=device, seed=args.seed, gamma=args.gamma, gae_lambda=args.gae_lambda, critic=args.critic, encoder=args.encoder, recurrent=args.recurrent)
    fvirt = load_fvirt(args.fvirt, device) if args.virt in ("kalman", "cnn") else None

    def wrap(e):
        return e if args.virt == "none" else VirtualizedEnv(e, mode=args.virt, fvirt=fvirt, device=device)

    env = wrap(make_env(args.env, env_cfg))
    trainer = PPOTrainer(env, ppo_cfg)

    meta = {
        "args": vars(args), "device": device, "env_config": vars(env_cfg), "ppo_config": vars(ppo_cfg),
        "git": git_state(), "python": platform.python_version(), "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None), "host_cpus": __import__("os").cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2))

    best = -1.0
    t0 = time.time()
    for it in range(1, args.iterations + 1):
        t_it = time.time()
        report = trainer.train_iteration()
        line = {"iteration": it, "wall_s": round(time.time() - t0, 1), "iter_s": round(time.time() - t_it, 2),
                "optimization": report["optimization"], **episode_stats(report["episodes"])}
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        rewards = {k: round(v["mean_reward"], 3) for k, v in report["optimization"].items()}
        print(f"it {it:4d}  {line['iter_s']:5.1f}s  reward {rewards}  "
              f"train conv {line.get('train_converged')}", flush=True)

        if it % args.eval_every == 0 or it == args.iterations:
            res = evaluate_policy(trainer.make_policy(), env_kind=args.env, n_dots=args.n_dots, trials=args.eval_trials,
                                  img_size=args.img_size, use_barriers=use_barriers,
                                  seed=args.validation_seed, wrap=wrap, reward_mode=args.reward_mode,
                                  tunnel_coupling=args.tunnel_coupling)
            res["iteration"] = it
            with open(run_dir / "evals.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            print("  eval:", format_summary(res), flush=True)
            key = res["convergence_rate"][1] + 1e-3 * res["score_curve"][-1]  # 5% radius, tie-break score
            if key > best:
                best = key
                trainer.save(run_dir / "best.pt")
        trainer.save(run_dir / "last.pt")


if __name__ == "__main__":
    main()
