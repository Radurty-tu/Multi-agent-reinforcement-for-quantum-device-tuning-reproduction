import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qadapt.env import EnvConfig, make_env  # noqa: E402
from qadapt.offpolicy import OffPolicyConfig, OffPolicyTrainer  # noqa: E402


def _trainer(algo, barriers=True, n=3, **kw):
    env = make_env("stub", EnvConfig(n_dots=n, num_envs=4, img_size=16, use_barriers=barriers, seed=0))
    cfg = OffPolicyConfig(algo=algo, buffer_size=256, batch_size=16, warmup_steps=16, seed=0, **kw)
    return OffPolicyTrainer(env, cfg)


@pytest.mark.parametrize("algo", ["maddpg", "facmac"])
@pytest.mark.parametrize("barriers", [True, False])
def test_train_steps_run_and_update_both_networks(algo, barriers):
    t = _trainer(algo, barriers)
    before = [p.clone() for p in t.actors.parameters()]
    stats = []
    for _ in range(10):
        _, _, s = t.train_step()
        stats += s
    assert stats and all(np.isfinite(list(x.values())).all() for x in stats)
    assert any(not torch.equal(a, b) for a, b in zip(before, t.actors.parameters()))
    acts = t.act(t.obs)
    assert acts["plunger"].shape == (4, 3) and acts["barrier"].shape == (4, 2)
    assert np.all(np.abs(acts["plunger"]) <= 1)


def test_actions_are_size_independent_and_checkpoint_roundtrips(tmp_path):
    t = _trainer("maddpg")
    for _ in range(5):
        t.train_step()
    t.save(tmp_path / "c.pt")
    t4 = _trainer("maddpg", n=4)
    t4.load(tmp_path / "c.pt")                      # shared per-role weights transfer across sizes
    obs = t4.env.reset(seed=1)
    assert t4.act(obs)["plunger"].shape == (4, 4)


def test_critic_learns_immediate_reward_on_fixed_batch():
    t = _trainer("maddpg", barriers=False, critic_lr=3e-3)
    for _ in range(8):
        t.collect_step()
    losses = [t.update()["critic_loss"] for _ in range(60)]
    assert np.mean(losses[-10:]) < np.mean(losses[:10])


def test_maddpg_actor_gradient_has_no_path_through_other_agents_actions():
    """Codex review: agent i's action must not receive gradient via other agents' Q_j."""
    t = _trainer("maddpg", barriers=False)
    for _ in range(4):
        t.collect_step()
    idx = np.arange(4)
    img = torch.as_tensor(t.buf["img"][idx]).float()
    v = torch.as_tensor(t.buf["v"][idx])
    a = torch.zeros(4, t.A, 1, requires_grad=True)
    q, _ = t._q(img, v, a, others_a=a.detach())
    q[:, 0].sum().backward()                         # Q of agent 0 only
    g = a.grad[:, :, 0]
    assert torch.all(g[:, 0] != 0) and torch.all(g[:, 1:] == 0)
    a2 = torch.zeros(4, t.A, 1, requires_grad=True)  # without detaching, the cross path exists
    q2, _ = t._q(img, v, a2)
    q2[:, 0].sum().backward()
    assert torch.any(a2.grad[:, 1:, 0] != 0)
