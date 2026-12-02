import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qadapt.dreamer import DreamerAgent, DreamerConfig  # noqa: E402
from qadapt.env import EnvConfig, make_env  # noqa: E402
from qadapt.evaluation import evaluate_policy  # noqa: E402


def _agent(barriers=False):
    env = make_env("stub", EnvConfig(n_dots=3, num_envs=4, img_size=16, use_barriers=barriers,
                                     terminate_radius=None, max_steps=10, seed=0))
    cfg = DreamerConfig(seq_len=8, batch=4, horizon=3, buffer_steps=400, warmup_steps=40, updates_per_step=1)
    return DreamerAgent(env, cfg)


@pytest.mark.parametrize("barriers", [False, True])
def test_dreamer_trains_and_acts(barriers):
    ag = _agent(barriers)
    stats = []
    for _ in range(25):
        stats += ag.train_step()[2]
    assert stats and all(np.isfinite(list(s.values())).all() for s in stats)
    res = evaluate_policy(ag.make_policy(), env_kind="stub", n_dots=3, trials=2, max_steps=3, img_size=16,
                          use_barriers=barriers)
    assert len(res["score_curve"]) == 3


def test_dreamer_checkpoint_roundtrip(tmp_path):
    ag = _agent()
    for _ in range(15):
        ag.train_step()
    ag.save(tmp_path / "d.pt")
    ag2 = _agent()
    ag2.load(tmp_path / "d.pt")
    obs = ag.env.reset(seed=3)
    a1, a2 = ag.make_policy()(obs), ag2.make_policy()(obs)
    assert np.allclose(a1["plunger"], a2["plunger"], atol=1e-5)


def test_dreamer_rejects_terminating_envs():
    env = make_env("stub", EnvConfig(n_dots=2, num_envs=2, img_size=16, terminate_radius=0.02))
    with pytest.raises(ValueError):
        DreamerAgent(env, DreamerConfig(buffer_steps=100))


def test_dreamer_rewards_are_aligned_with_env_transitions():
    ag = _agent()
    rewards = []
    orig_step = ag.env.step

    def spy(actions):
        res = orig_step(actions)
        rewards.append(res.reward["plunger"].mean(1).copy())
        return res
    ag.env.step = spy
    for _ in range(5):
        ag.collect_step()
    for t in range(5):                       # reward of action at row t is stored on row t + 1
        assert np.allclose(ag.buf["r"][t + 1], rewards[t])


def test_dreamer_fresh_policies_evaluate_identically():
    ag = _agent()
    for _ in range(15):
        ag.train_step()
    kw = dict(env_kind="stub", n_dots=3, trials=3, max_steps=4, img_size=16, use_barriers=False)
    torch.manual_seed(1)
    r1 = evaluate_policy(ag.make_policy(), **kw)
    torch.manual_seed(2)                     # unrelated RNG state must not matter
    r2 = evaluate_policy(ag.make_policy(), **kw)
    assert r1["score_curve"] == r2["score_curve"]


def test_dreamer_rejects_manual_reset_envs():
    env = make_env("stub", EnvConfig(n_dots=2, num_envs=2, img_size=16, terminate_radius=None, autoreset=False))
    with pytest.raises(ValueError):
        DreamerAgent(env, DreamerConfig(buffer_steps=100))
