"""Evaluate a trained checkpoint with the paper Table 1 protocol, optionally zero-shot on other sizes.

Example:
    python scripts/evaluate.py experiments/ippo-n4/best.pt --n-dots 2 4 6 8 --trials 100

    python scripts/evaluate.py center --n-dots 2 4 --no-barriers --out experiments/center-floor

Use "center" instead of a checkpoint for the sanity-floor policy (every gate at mid-range).
Appends results to <checkpoint dir>/eval_<checkpoint stem>.jsonl (or --out for "center").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qadapt.env import EnvConfig, make_env
from qadapt.evaluation import center_policy, evaluate_policy, format_summary
from qadapt.rl import PPOConfig, PPOTrainer
from qadapt.virtualization.wrapper import VirtualizedEnv, load_fvirt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help='path to a .pt checkpoint, or "center"')
    ap.add_argument("--env", default="qarray", choices=["stub", "qarray"])
    ap.add_argument("--n-dots", type=int, nargs="+", default=None, help="default: training size")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--img-size", type=int, default=None, help="default: training size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-barriers", action="store_true", help='only for "center"')
    ap.add_argument("--out", default=None, help='output directory for "center"')
    ap.add_argument("--tunnel-coupling", action="store_true", help='only for "center"')
    ap.add_argument("--reward-mode", default="gate", choices=["gate", "dot"],
                    help='only for "center" (checkpoints use their training config); affects mean_reward_curve only')
    args = ap.parse_args()

    if args.checkpoint == "center":
        out = Path(args.out or "experiments/center-floor")
        out.mkdir(parents=True, exist_ok=True)
        for n in args.n_dots or [2, 4]:
            res = evaluate_policy(center_policy, env_kind=args.env, n_dots=n, trials=args.trials,
                                  max_steps=args.max_steps, img_size=args.img_size or 16,
                                  use_barriers=not args.no_barriers, seed=args.seed,
                                  reward_mode=args.reward_mode, tunnel_coupling=args.tunnel_coupling)
            res.update(policy="center", device="cpu")
            with open(out / "eval_center.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            print(format_summary(res) + "  [center floor]", flush=True)
        return

    ckpt = Path(args.checkpoint)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    meta = json.loads((ckpt.parent / "config.json").read_text())
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    use_barriers = bool(state["use_barriers"])
    img = args.img_size or meta["args"]["img_size"]
    sizes = args.n_dots or [state["n_dots"]]
    cfg = dict(state.get("config", {}), device=device)
    virt = meta["args"].get("virt", "none")
    fvirt = load_fvirt(meta["args"]["fvirt"], device) if virt in ("kalman", "cnn") else None

    def wrap(e):
        return e if virt == "none" else VirtualizedEnv(e, mode=virt, fvirt=fvirt, device=device)

    for n in sizes:
        # The trainer only needs an env to size its policies; shared weights are size-independent.
        # shell env only sizes the policies; no termination (required by Dreamer, harmless for others)
        shell = make_env(args.env, EnvConfig(n_dots=n, num_envs=1, img_size=img, use_barriers=use_barriers,
                                             terminate_radius=None))
        if "dreamer_config" in state:   # compact Dreamer-style agent (scripts/train_dreamer.py)
            from qadapt.dreamer import DreamerAgent, DreamerConfig
            agent = DreamerAgent(shell, DreamerConfig(**dict(state["dreamer_config"], device=device,
                                                             buffer_steps=64)))
            agent.load(ckpt)
            policy = agent.make_policy()   # fresh recurrent state for this evaluation
        else:
            if "actors" in state:   # MADDPG / FACMAC checkpoint (scripts/train_offpolicy.py)
                from qadapt.offpolicy import OffPolicyConfig, OffPolicyTrainer
                trainer = OffPolicyTrainer(shell, OffPolicyConfig(**dict(cfg, buffer_size=1)))
            else:
                trainer = PPOTrainer(shell, PPOConfig(**cfg))
            trainer.load(ckpt)
            policy = (lambda o: trainer.act(o, deterministic=True)) if "actors" in state else trainer.make_policy()
        res = evaluate_policy(policy, env_kind=args.env, n_dots=n,

                              trials=args.trials, max_steps=args.max_steps, img_size=img,
                              use_barriers=use_barriers, seed=args.seed, wrap=wrap,
                              reward_mode=meta["args"].get("reward_mode", "gate"),
                              tunnel_coupling=meta["args"].get("tunnel_coupling", False))
        res.update(device=device, virt=virt, checkpoint=str(ckpt), trained_n_dots=state["n_dots"], zero_shot=n != state["n_dots"])
        with open(ckpt.parent / f"eval_{ckpt.stem}.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(format_summary(res) + ("  [zero-shot]" if res["zero_shot"] else ""), flush=True)


if __name__ == "__main__":
    main()
