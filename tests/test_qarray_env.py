import numpy as np
import pytest

pytest.importorskip("qarray")

from qadapt.env import EnvConfig, check_obs, check_step, make_env  # noqa: E402
from qadapt.env.device import render_csds, sample_device  # noqa: E402


def _rand_actions(env, rng):
    B, N = env.num_envs, env.n_dots
    return {"plunger": rng.uniform(-1, 1, (B, N)), "barrier": rng.uniform(-1, 1, (B, N - 1))}


def _oracle(env):
    t, N = env.ground_truth()["target_v"], env.n_dots
    return {"plunger": t[:, :N], "barrier": t[:, N:]}


# ----------------------------------------------------------------------------- physics

@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_target_is_centre_of_single_electron_region(n):
    rng = np.random.default_rng(n)
    for _ in range(20):
        dev = sample_device(n, rng)
        v = np.concatenate([dev.vp_target * dev.scale, dev.vb_target])
        assert np.all(dev.model(dev.vb_target).ground_state_open(v[None])[0] == 1)


def test_one_simulator_volt_is_one_transition_spacing():
    rng = np.random.default_rng(0)
    spacings = []
    for _ in range(30):
        dev = sample_device(3, rng)
        m = dev.model(dev.vb_target)
        v = np.concatenate([dev.vp_target * dev.scale, dev.vb_target])
        s = np.linspace(0, 4, 801)
        pts = np.repeat(v[None], len(s), 0)
        pts[:, 1] += s * dev.scale[1]
        occ = m.ground_state_open(pts)[:, 1]
        steps = s[np.flatnonzero(np.diff(occ) > 0) + 1]
        spacings.append(steps[1] - steps[0])
    assert np.median(spacings) == pytest.approx(1.0, abs=0.1)


def test_crosstalk_has_unit_diagonal_and_paper_ranges():
    dev = sample_device(4, np.random.default_rng(1))
    ct = dev.crosstalk()
    assert np.allclose(np.diag(ct), 1.0)
    off = ct[np.arange(3), np.arange(1, 4)]
    assert np.all((off > 0.29) & (off < 0.75))  # 0.3-0.7 coupling / 0.95-1.0 lever arm


def test_far_scans_are_noise_and_empty_scans_are_flat():
    rng = np.random.default_rng(2)
    dev = sample_device(2, rng)
    vb = dev.vb_target
    far = render_csds(dev, dev.model(vb), dev.vp_target + 80, vb, 24, rng)[0]
    assert abs(far.mean()) < 0.02 and 0.03 < far.std() < 0.07   # contrast 0, sigma 0.05
    empty = render_csds(dev, dev.model(vb), dev.vp_target - 6, vb, 24, rng)[0]
    assert empty.std() < 0.05                                    # no charge transitions in window
    near = render_csds(dev, dev.model(vb), dev.vp_target, vb, 24, rng)[0]
    assert near.std() > empty.std()


def test_barrier_changes_interdot_capacitance():
    dev = sample_device(3, np.random.default_rng(3))
    lo, mid, hi = (dev.cdd(dev.vb_target + d)[0, 1] for d in (-5.0, 0.0, 5.0))
    assert lo < mid < hi and mid == pytest.approx(0.12)


# ----------------------------------------------------------------------------- contract

@pytest.mark.parametrize("n_dots", [2, 4])
def test_qarray_env_satisfies_contract(n_dots):
    cfg = EnvConfig(n_dots=n_dots, num_envs=3, img_size=16, seed=4)
    env = make_env("qarray", cfg)
    check_obs(env.reset(), cfg)
    rng = np.random.default_rng(4)
    for _ in range(2):
        check_step(env.step(_rand_actions(env, rng)), cfg)
    gt = env.ground_truth()
    assert gt["crosstalk"].shape == (3, n_dots, n_dots)
    assert gt["cdd_nn"].shape == (3, n_dots - 1)


def test_qarray_oracle_terminates_with_full_reward():
    cfg = EnvConfig(n_dots=3, num_envs=4, img_size=16, seed=5)
    env = make_env("qarray", cfg)
    env.reset()
    res = env.step(_oracle(env))
    assert res.terminated.all() and res.info["converged"].all()
    assert np.allclose(res.reward["plunger"], 1.0, atol=1e-4)
    assert np.allclose(res.reward["barrier"], 1.0, atol=1e-4)


def test_qarray_reward_distance_is_in_simulator_volts():
    """Moving one plunger by exactly 1 simulator volt from target gives reward 0.5."""
    cfg = EnvConfig(n_dots=2, num_envs=1, img_size=16, seed=6, terminate_radius=None)
    env = make_env("qarray", cfg)
    env.reset()
    a = _oracle(env)
    a["plunger"] = a["plunger"].copy()
    a["plunger"][0, 0] += 2.0 / env.ground_truth()["tuning_range"][0, 0]  # +1 sim volt
    res = env.step(a)
    assert res.reward["plunger"][0, 0] == pytest.approx(0.5, abs=1e-4)
    assert res.reward["plunger"][0, 1] == pytest.approx(1.0, abs=1e-4)


def test_qarray_seed_determinism_and_reset_done_isolation():
    cfg = EnvConfig(n_dots=2, num_envs=3, img_size=16, autoreset=False, terminate_radius=None)
    a, b = make_env("qarray", cfg), make_env("qarray", cfg)
    oa, ob = a.reset(seed=9), b.reset(seed=9)
    for k in oa:
        assert np.array_equal(oa[k], ob[k])
    after = a.reset_done(np.array([False, True, False]))
    for k in oa:
        assert np.array_equal(oa[k][[0, 2]], after[k][[0, 2]])


def test_barriers_disabled_hold_target():
    cfg = EnvConfig(n_dots=3, num_envs=2, img_size=16, use_barriers=False, seed=7)
    env = make_env("qarray", cfg)
    env.reset()
    res = env.step(_rand_actions(env, np.random.default_rng(7)))
    assert np.allclose(res.info["dist_frac"][:, 3:], 0.0)
    assert np.allclose(res.reward["barrier"], 1.0)


def test_dot_reward_sees_crosstalk_gate_reward_does_not():
    """Moving only plunger 1 off target: gate reward penalises only agent 1; dot reward also
    penalises the neighbouring dots through cross-talk."""
    res = {}
    for mode in ("gate", "dot"):
        cfg = EnvConfig(n_dots=3, num_envs=1, img_size=16, seed=13, terminate_radius=None, reward_mode=mode)
        env = make_env("qarray", cfg)
        env.reset()
        a = _oracle(env)
        a["plunger"] = a["plunger"].copy()
        a["plunger"][0, 1] += 2.0 * 1.5 / env.ground_truth()["tuning_range"][0, 1]   # +1.5 sim V
        res[mode] = env.step(a).reward["plunger"][0]
    assert np.isclose(res["gate"][0], 1.0) and np.isclose(res["gate"][2], 1.0) and res["gate"][1] < 0.5
    assert res["dot"][0] < 0.99 and res["dot"][2] < 0.99
    assert np.isclose(res["dot"][1], res["gate"][1], atol=1e-5)   # unit diagonal: own term identical


def test_dot_reward_is_one_at_target_and_invalid_mode_rejected():
    cfg = EnvConfig(n_dots=3, num_envs=2, img_size=16, seed=14, reward_mode="dot")
    env = make_env("qarray", cfg)
    env.reset()
    assert np.allclose(env.step(_oracle(env)).reward["plunger"], 1.0, atol=1e-4)
    with pytest.raises(ValueError):
        make_env("qarray", EnvConfig(reward_mode="charge"))


def test_tunnel_option_off_keeps_default_devices_and_images():
    """Opt-in physics must not change default device streams (reproducibility of earlier runs)."""
    a = sample_device(3, np.random.default_rng(21))
    b = sample_device(3, np.random.default_rng(21), sensor_asymmetry=False)
    assert np.array_equal(a.cds, b.cds) and np.array_equal(a.cgd, b.cgd)
    cfg = EnvConfig(n_dots=3, num_envs=2, img_size=16, seed=22)
    o1, o2 = make_env("qarray", cfg).reset(), make_env("qarray", cfg).reset()
    assert np.array_equal(o1["csd"], o2["csd"])


def test_tunnel_coupling_grows_with_barrier_and_changes_images():
    dev = sample_device(2, np.random.default_rng(23), sensor_asymmetry=True)
    t = [dev.tunnel(dev.vb_target + d)[0] for d in (-6.0, 0.0, 6.0)]
    assert t[0] < t[1] < t[2]
    dev.tel_p, dev.p_lead, dev.p_inter = 0.0, 1.0, 1.0
    vb = dev.vb_target + 6.0
    plain = render_csds(dev, dev.model(vb), dev.vp_target, vb, 32, np.random.default_rng(0))
    tun = render_csds(dev, dev.model(vb), dev.vp_target, vb, 32, np.random.default_rng(0), tunnel_coupling=True)
    assert np.abs(tun - plain).max() > 1e-3
    env = make_env("qarray", EnvConfig(n_dots=2, num_envs=2, img_size=16, seed=24, tunnel_coupling=True))
    check_obs(env.reset(), env.config)
