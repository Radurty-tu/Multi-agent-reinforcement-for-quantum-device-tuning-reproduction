import numpy as np
import pytest

pytest.importorskip("qarray")
torch = pytest.importorskip("torch")

from qadapt.env import EnvConfig, check_step, make_env  # noqa: E402
from qadapt.virtualization.data import generate, pair_labels  # noqa: E402
from qadapt.virtualization.kalman import CrosstalkKalman  # noqa: E402
from qadapt.virtualization.model import FVirt  # noqa: E402
from qadapt.virtualization.wrapper import VirtualizedEnv  # noqa: E402


def _cfg(**kw):
    base = dict(n_dots=3, num_envs=2, img_size=16, seed=0, terminate_radius=None)
    base.update(kw)
    return EnvConfig(**base)


def test_pair_labels_and_masks():
    ct = np.arange(16, dtype=float).reshape(4, 4)
    y, m = pair_labels(ct, 0)
    assert y[:3].tolist() == [ct[0, 1], ct[1, 0], ct[2, 0]] and m.tolist() == [True, True, True, False]
    y, m = pair_labels(ct, 2)
    assert y[[0, 1, 3]].tolist() == [ct[2, 3], ct[3, 2], ct[1, 3]] and m.tolist() == [True, True, False, True]


def test_generate_shapes():
    d = generate(3, configs_per_device=2, n_dots=4, img_size=16, seed=0)
    assert d["X"].shape == (18, 1, 16, 16) and d["Y"].shape == (18, 4) and d["mask"].shape == (18, 4)


def test_kalman_shrinks_variance_and_moves_toward_observation():
    kf = CrosstalkKalman(1, 3)
    var0, mean0 = kf.var.copy(), kf.mean.copy()
    y = np.full((1, 2, 4), 0.9)
    lv = np.full((1, 2, 4), np.log(1e-3))
    for _ in range(5):
        kf.update(y, lv)
    assert np.all(kf.var < var0)
    assert np.all(np.abs(kf.mean - 0.9) < np.abs(mean0 - 0.9))
    kf.reset()
    assert np.allclose(kf.var, var0) and np.allclose(kf.mean, mean0)


def test_kalman_ignores_very_uncertain_observations():
    kf = CrosstalkKalman(1, 2)
    mean0 = kf.mean.copy()
    kf.update(np.full((1, 1, 4), 5.0), np.full((1, 1, 4), 1.0 + np.log(1e6)))
    assert np.allclose(kf.mean, mean0, atol=1e-4)


def test_identity_mode_reproduces_plain_env():
    a, b = make_env("qarray", _cfg()), VirtualizedEnv(make_env("qarray", _cfg()), mode="identity")
    oa, ob = a.reset(), b.reset()
    rng = np.random.default_rng(0)
    for _ in range(3):
        act = {"plunger": rng.uniform(-1, 1, (2, 3)), "barrier": rng.uniform(-1, 1, (2, 2))}
        ra, rb = a.step(act), b.step(act)
        for k in ra.obs:
            assert np.allclose(ra.obs[k], rb.obs[k])
        assert np.allclose(ra.reward["plunger"], rb.reward["plunger"])


def test_oracle_virtual_move_changes_only_own_dot():
    """With the true Φ, an agent's intended move shifts only its own dot's continuous charge."""
    env = VirtualizedEnv(make_env("qarray", _cfg(num_envs=1)), mode="oracle")
    obs = env.reset()
    ct = env.ground_truth()["crosstalk"][0].astype(float)
    rng_p = env.gate_ranges()[0, :3].astype(float)
    v0 = obs["plunger_v"][0].astype(float)
    a = v0.copy()
    a[1] = np.clip(v0[1] + 0.02, -1, 1)
    res = env.step({"plunger": a[None], "barrier": obs["barrier_v"]})
    dv_sim = (res.obs["plunger_v"][0] - v0) * rng_p / 2.0
    dn = ct @ dv_sim
    assert abs(dn[1]) > 0.5 and np.allclose(dn[[0, 2]], 0.0, atol=1e-3)
    assert not np.isclose(res.obs["plunger_v"][0, 0], v0[0])  # neighbours were compensated


@pytest.mark.parametrize("mode", ["kalman", "cnn"])
def test_learned_modes_satisfy_contract(mode):
    cfg = _cfg(num_envs=3, autoreset=True, max_steps=2)
    env = VirtualizedEnv(make_env("qarray", cfg), mode=mode, fvirt=FVirt())
    env.reset()
    rng = np.random.default_rng(1)
    for _ in range(3):
        res = env.step({"plunger": rng.uniform(-1, 1, (3, 3)), "barrier": rng.uniform(-1, 1, (3, 2))})
        check_step(res, cfg)
        assert "virt_abs_err" in res.info
    phi = env.phi()
    assert phi.shape == (3, 3, 3) and np.allclose(phi[:, np.arange(3), np.arange(3)], 1.0)


class _ConstFVirt(torch.nn.Module):
    """Dummy estimator returning fixed (possibly absurd) predictions."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        b = x.shape[0]
        return torch.full((b, 4), self.value), torch.zeros(b, 4)


@pytest.mark.parametrize("value", [1.0, 25.0, -3.0])
def test_bad_estimates_never_crash_or_explode(value):
    """Regression (review): mean=1 gave Φ=[[1,1],[1,1]] -> singular solve."""
    cfg = _cfg(n_dots=2, num_envs=2)
    env = VirtualizedEnv(make_env("qarray", cfg), mode="cnn", fvirt=_ConstFVirt(value))
    env.reset()
    res = env.step({"plunger": np.zeros((2, 2)), "barrier": np.zeros((2, 1))})
    check_step(res, cfg)
    phi = env.phi()
    assert np.all(phi[:, 0, 1] <= 0.75) and np.all(phi[:, 0, 1] >= 0.0)
    assert "virt_fallback" in res.info


def test_true_crosstalk_is_well_conditioned():
    """The fallback threshold must never trigger on physically valid matrices."""
    from qadapt.env.device import sample_device
    from qadapt.virtualization.wrapper import MAX_CONDITION
    rng = np.random.default_rng(0)
    worst = max(np.linalg.cond(sample_device(n, rng).crosstalk()) for n in (2, 4, 8) for _ in range(1000))
    assert worst < MAX_CONDITION / 10
    # clipped extremes: all nearest couplings at their upper bound
    kf = CrosstalkKalman(1, 8)
    kf.mean[:] = 10.0
    assert np.linalg.cond(kf.phi()[0]) < MAX_CONDITION
    kf2 = CrosstalkKalman(1, 2)   # 2 dots: clipped Φ has det >= 1 - 0.737^2 > 0.45, never singular
    kf2.mean[:] = 10.0
    assert np.linalg.det(kf2.phi()[0]) > 0.45


def test_oracle_virtualization_decouples_dot_rewards():
    """With dot rewards and the true Φ, one agent's move leaves the other agents' rewards at 1."""
    cfg = _cfg(num_envs=1, reward_mode="dot", use_barriers=False)
    env = VirtualizedEnv(make_env("qarray", cfg), mode="oracle")
    env.reset()
    t = env.ground_truth()["target_v"]
    # put the device exactly on target through the unwrapped env, then hand the state back
    env._obs = env.env.step({"plunger": t[:, :3], "barrier": t[:, 3:]}).obs
    obs_v = env._obs["plunger_v"].copy()
    a = obs_v.copy()
    a[0, 1] += 0.03
    r = env.step({"plunger": a, "barrier": t[:, 3:]}).reward["plunger"][0]
    assert r[1] < 0.95 and np.allclose(r[[0, 2]], 1.0, atol=1e-3)


def test_closed_loop_estimator_curves_recorded():
    from qadapt.evaluation import evaluate_policy, center_policy
    res = evaluate_policy(center_policy, n_dots=3, trials=2, max_steps=3, img_size=16, use_barriers=False,
                          wrap=lambda e: VirtualizedEnv(e, mode="kalman", fvirt=FVirt()))
    assert len(res["virt_abs_err_curve"]) == 3 and len(res["virt_post_std_curve"]) == 3
    assert all(np.isfinite(res["virt_post_std_curve"]))
