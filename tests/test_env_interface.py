import numpy as np
import pytest

from qadapt.env import EnvConfig, check_obs, check_step, make_env
from qadapt.env.rewards import barrier_reward, plunger_reward


def _actions(env, rng=None, p=None, b=None):
    B, N = env.num_envs, env.n_dots
    rng = rng or np.random.default_rng(0)
    return {
        "plunger": p if p is not None else rng.uniform(-1, 1, (B, N)),
        "barrier": b if b is not None else rng.uniform(-1, 1, (B, N - 1)),
    }


def _oracle(env):
    t = env.ground_truth()["target_v"]
    return _actions(env, p=t[:, : env.n_dots], b=t[:, env.n_dots:])


# ----------------------------------------------------------------------------- rewards

def test_reward_anchor_points():
    assert plunger_reward(np.array([0.0]))[0] == pytest.approx(1.0)
    assert plunger_reward(np.array([1.0]))[0] == pytest.approx(0.5, abs=1e-6)
    assert plunger_reward(np.array([40.0, 100.0])).tolist() == [0.0, 0.0]
    assert barrier_reward(np.array([1.0]))[0] == pytest.approx(0.5, abs=1e-6)
    assert barrier_reward(np.array([6.0]))[0] == pytest.approx(0.0, abs=1e-6)


def test_reward_monotone_decreasing():
    d = np.linspace(0, 50, 500)
    assert np.all(np.diff(plunger_reward(d)) <= 0)
    assert np.all(np.diff(barrier_reward(d)) <= 0)


# ----------------------------------------------------------------------------- stub contract

@pytest.mark.parametrize("n_dots", [2, 4, 8])
def test_stub_satisfies_contract(n_dots):
    cfg = EnvConfig(n_dots=n_dots, num_envs=5, img_size=32, seed=1)
    env = make_env("stub", cfg)
    check_obs(env.reset(), cfg)
    rng = np.random.default_rng(1)
    for _ in range(3):
        check_step(env.step(_actions(env, rng)), cfg)


def test_oracle_action_terminates_with_full_reward():
    cfg = EnvConfig(n_dots=4, num_envs=6, img_size=32, seed=2)
    env = make_env("stub", cfg)
    env.reset()
    res = env.step(_oracle(env))
    assert res.terminated.all() and not res.truncated.any()
    assert res.info["converged"].all()
    assert np.allclose(res.reward["plunger"], 1.0) and np.allclose(res.reward["barrier"], 1.0)
    assert np.allclose(res.info["score"], 1.0)


def test_truncation_and_autoreset_counters():
    cfg = EnvConfig(n_dots=3, num_envs=4, img_size=16, max_steps=5, terminate_radius=None, seed=3)
    env = make_env("stub", cfg)
    env.reset()
    for t in range(1, 6):
        res = env.step(_actions(env))
        assert (res.info["episode_step"] == t).all()
        assert (res.info["n_csd"] == (t + 1) * (cfg.n_dots - 1)).all()
    assert res.truncated.all() and not res.terminated.any()
    res = env.step(_actions(env))  # first step of the new episodes
    assert (res.info["episode_step"] == 1).all()


def test_reset_done_without_autoreset():
    cfg = EnvConfig(n_dots=2, num_envs=3, img_size=16, autoreset=False, seed=4)
    env = make_env("stub", cfg)
    env.reset()
    res = env.step(_oracle(env))
    assert res.terminated.all()
    before = env.ground_truth()["target_v"].copy()
    env.reset_done(np.array([True, False, False]))
    after = env.ground_truth()["target_v"]
    assert not np.allclose(before[0], after[0]) and np.allclose(before[1:], after[1:])


def test_seed_determinism():
    cfg = EnvConfig(n_dots=4, num_envs=2, img_size=16)
    a, b = make_env("stub", cfg), make_env("stub", cfg)
    oa, ob = a.reset(seed=7), b.reset(seed=7)
    for k in oa:
        assert np.array_equal(oa[k], ob[k])


def test_barriers_disabled_are_held_at_target():
    cfg = EnvConfig(n_dots=3, num_envs=2, img_size=16, use_barriers=False, seed=5)
    env = make_env("stub", cfg)
    env.reset()
    res = env.step(_actions(env))
    assert np.allclose(res.info["dist_frac"][:, cfg.n_dots:], 0.0)
    assert np.allclose(res.reward["barrier"], 1.0)


def test_stub_obs_encodes_target_offset():
    """Learnability: the blob in pair CSD k must move with plunger k's offset."""
    cfg = EnvConfig(n_dots=2, num_envs=1, img_size=33, terminate_radius=None, seed=6)
    env = make_env("stub", cfg)
    env.reset()
    t = env.ground_truth()["target_v"][0]
    peaks = []
    for dv in (-0.3, 0.0, 0.3):
        res = env.step(_actions(env, p=np.array([[t[0] + dv, t[1]]]), b=np.array([[t[2]]])))
        img = res.obs["csd"][0, 0]
        peaks.append(np.unravel_index(np.argmax(img), img.shape)[0])
    assert np.allclose(env.ground_truth()["target_v"][0], t), "target must not change mid-test"
    assert peaks[0] > peaks[1] > peaks[2]  # offset = target - v shrinks as v grows
