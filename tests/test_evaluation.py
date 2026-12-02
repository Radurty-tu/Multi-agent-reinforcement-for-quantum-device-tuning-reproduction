import numpy as np

from qadapt.env import make_env, EnvConfig
from qadapt.evaluation import eval_seeds, evaluate_policy


def _oracle_for(n_dots, use_barriers=True):
    """Policy that reads nothing but jumps to target: built from the same seeded devices."""
    envs = [make_env("stub", EnvConfig(n_dots=n_dots, num_envs=1, img_size=8, use_barriers=use_barriers,
                                       terminate_radius=None, autoreset=False)) for _ in range(5)]
    for e, s in zip(envs, eval_seeds(5)):
        e.reset(seed=s)
    t = np.concatenate([e.ground_truth()["target_v"] for e in envs])
    return lambda obs: {"plunger": t[:, :n_dots], "barrier": t[:, n_dots:]}


def test_oracle_converges_at_step_one_on_eval_devices():
    res = evaluate_policy(_oracle_for(3), env_kind="stub", n_dots=3, trials=5, max_steps=4, img_size=8)
    assert res["convergence_rate"] == [1.0, 1.0, 1.0]
    assert res["mean_steps_converged"] == [1.0, 1.0, 1.0]
    assert np.isclose(res["score_curve"][-1], 1.0)


def test_do_nothing_policy_rarely_converges():
    hold = lambda obs: {"plunger": obs["plunger_v"], "barrier": obs["barrier_v"]}
    res = evaluate_policy(hold, env_kind="stub", n_dots=3, trials=8, max_steps=3, img_size=8)
    assert res["convergence_rate"][0] < 0.5
    assert len(res["score_curve"]) == 3


def test_eval_seeds_disjoint_from_training_seeds():
    s = eval_seeds(100)
    assert len(set(s)) == 100 and min(s) >= 1_000_000


def test_csd_curve_counts_reset_and_virt_fields_are_explicit():
    hold = lambda obs: {"plunger": obs["plunger_v"], "barrier": obs["barrier_v"]}
    res = evaluate_policy(hold, env_kind="stub", n_dots=4, trials=3, max_steps=3, img_size=8)
    assert res["csd_curve"] == [6.0, 9.0, 12.0]           # (step + 1) * (N - 1)
    assert res["virt_fallback_rate"] is None and res["virt_clipped_rate_curve"] is None


def test_eval_records_spread_and_per_device_first_hits():
    res = evaluate_policy(_oracle_for(3), env_kind="stub", n_dots=3, trials=5, max_steps=3, img_size=8)
    assert len(res["score_std_curve"]) == 3 and len(res["best_joint_dist_std_curve"]) == 3
    assert np.array(res["first_hit"]).shape == (5, 3) and np.all(np.array(res["first_hit"]) == 1)
    assert res["virt_abs_err_curve"] is None and res["virt_post_std_curve"] is None
