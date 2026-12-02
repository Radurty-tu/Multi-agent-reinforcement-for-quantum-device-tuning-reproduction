"""Evaluation protocol shared by training, evaluation and baseline scripts.

Paper Table 1 protocol (arXiv:2607.09422), as we implement it:
  * ``trials`` independent devices from held-out seeds, ``max_steps`` = 100 measurement cycles each.
  * A trial counts as converged at radius r if, at some step, *all* agents are simultaneously within
    r of their target (r = 2 / 5 / 10 % of each agent's tuning range). Steps-to-convergence is the
    first such step, averaged over converged trials only. [ours: first hit; the paper's text says
    runs "terminate" within the radius, which is the same event]
  * Episodes run the full horizon (no early termination) so every radius and the score curve are
    measured on the same trajectories.
Also records the mean score / best joint distance as a function of CSD acquisitions (paper Fig. 3).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable, Dict, Optional

import numpy as np

from .env import CONVERGENCE_RADII, EnvConfig, make_env

EVAL_SEED_OFFSET = 1_000_000  # evaluation devices never overlap training seeds


def evaluate_policy(policy: Callable[[Dict[str, np.ndarray]], Dict[str, np.ndarray]], *,
                    env_kind: str = "qarray", n_dots: int = 4, trials: int = 100,
                    max_steps: int = 100, img_size: int = 48, use_barriers: bool = True,
                    seed: int = 0, wrap: Optional[Callable] = None, reward_mode: str = "gate",
                    tunnel_coupling: bool = False) -> Dict:
    """Run ``trials`` devices; ``policy(obs) -> actions`` is called on the stacked batch.

    Trial i is a single-device env reset with seed ``eval_seeds(trials, seed)[i]``, so classical
    baselines (which run one device at a time) can be evaluated on exactly the same devices and
    start voltages by resetting with the same seeds. ``wrap(env) -> env`` is applied to each trial
    env (e.g. a VirtualizedEnv for QADAPT).
    """
    cfg = EnvConfig(n_dots=n_dots, num_envs=1, img_size=img_size, max_steps=max_steps,
                    terminate_radius=None, use_barriers=use_barriers, autoreset=False,
                    reward_mode=reward_mode,   # affects only mean_reward_curve, not convergence
                    tunnel_coupling=tunnel_coupling)
    envs = [make_env(env_kind, cfg) for _ in range(trials)]
    if wrap is not None:
        envs = [wrap(e) for e in envs]
    obs = _stack([e.reset(seed=s) for e, s in zip(envs, eval_seeds(trials, seed))])
    radii = np.asarray(CONVERGENCE_RADII)
    first_hit = np.full((trials, len(radii)), -1, dtype=np.int64)
    score_curve, joint_curve, reward_curve, csd_curve = [], [], [], []
    score_std, joint_std = [], []                       # across devices, for the paper's half-std bands
    virt = {"virt_fallback": [], "virt_clipped": []}   # per-step fraction of trials (wrapped envs only)
    est = {"virt_abs_err": [], "virt_post_std": []}    # closed-loop estimator diagnostics (wrapped envs)
    for t in range(1, max_steps + 1):
        actions = policy(obs)
        results = [e.step({k: v[i:i + 1] for k, v in actions.items()}) for i, e in enumerate(envs)]
        res = _stack_results(results)
        newly = res.info["converged"] & (first_hit < 0)
        first_hit[newly] = t
        score_curve.append(float(res.info["score"].mean()))
        joint_curve.append(float(res.info["best_joint_dist"].mean()))
        score_std.append(float(res.info["score"].std()))
        joint_std.append(float(res.info["best_joint_dist"].std()))
        r = [res.reward["plunger"]] + ([res.reward["barrier"]] if use_barriers else [])
        reward_curve.append(float(np.concatenate(r, axis=1).mean()))
        csd_curve.append(float(res.info["n_csd"].mean()))   # cumulative, includes the reset scan
        for k in virt:
            if k in res.info:
                virt[k].append(float(np.mean(res.info[k])))
        for k in est:
            if k in res.info:
                est[k].append(float(np.nanmean(res.info[k])))
        obs = res.obs
    conv = first_hit > 0
    out = {
        "env_kind": env_kind, "n_dots": n_dots, "trials": trials, "max_steps": max_steps,
        "img_size": img_size, "use_barriers": use_barriers, "seed": seed, "reward_mode": reward_mode,
        "tunnel_coupling": tunnel_coupling,
        "device_seeds": [eval_seeds(trials, seed)[0], eval_seeds(trials, seed)[-1]],
        "radii": radii.tolist(),
        "convergence_rate": conv.mean(axis=0).tolist(),
        "mean_steps_converged": [float(first_hit[conv[:, j], j].mean()) if conv[:, j].any() else None
                                 for j in range(len(radii))],
        "csd_per_step": n_dots - 1,
        "csd_curve": csd_curve,          # x-axis for the curves below: actual info["n_csd"]
        "score_curve": score_curve,
        "score_std_curve": score_std,
        "best_joint_dist_curve": joint_curve,
        "best_joint_dist_std_curve": joint_std,
        # per device: first step with all agents within each radius (-1 = never), device seed order
        "first_hit": first_hit.tolist(),
        "mean_reward_curve": reward_curve,
        "final_dist_frac_mean": float(res.info["dist_frac"].mean()),
    }
    for k, curve in virt.items():
        # None = not applicable (no virtualization wrapper); otherwise per-step rate and overall rate
        out[f"{k}_rate_curve"] = curve or None
        out[f"{k}_rate"] = float(np.mean(curve)) if curve else None
    for k, curve in est.items():
        # cross-talk estimate error / Kalman posterior std vs step under the evaluated policy
        # (ground truth used for this metric only; None without a learned estimator)
        out[f"{k}_curve"] = curve or None
    return out


def center_policy(obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Sanity floor: ignore all measurements and set every gate to the middle of its range."""
    return {"plunger": np.zeros_like(obs["plunger_v"]), "barrier": np.zeros_like(obs["barrier_v"])}


def eval_seeds(trials: int, seed: int = 0) -> list:
    """Device seeds for evaluation trial i; disjoint from training seeds. Baselines must use these."""
    return [EVAL_SEED_OFFSET + 1000 * seed + i for i in range(trials)]


def _stack(obs_list):
    return {k: np.concatenate([o[k] for o in obs_list]) for k in obs_list[0]}


def _stack_results(results):
    return SimpleNamespace(
        obs=_stack([r.obs for r in results]),
        reward=_stack([r.reward for r in results]),
        info=_stack([r.info for r in results]),
    )


def format_summary(result: Dict) -> str:
    rates = " / ".join(f"{100 * r:.0f}" for r in result["convergence_rate"])
    steps = " / ".join("n/a" if s is None else f"{s:.1f}" for s in result["mean_steps_converged"])
    return (f"{result['n_dots']} dots, {result['trials']} trials: convergence % (2/5/10%) {rates}; "
            f"mean steps {steps}; final score {result['score_curve'][-1]:.3f}")
