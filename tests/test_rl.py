import numpy as np
import pytest
import torch
from torch.distributions import Normal
from torch.distributions.transforms import TanhTransform
from qadapt.env import EnvConfig,make_env
from qadapt.rl import PPOConfig,PPOTrainer
from qadapt.rl.ppo import ActorCritic

torch.set_num_threads(2)


def test_squashed_log_probability_matches_distribution_and_is_finite_at_extremes():
    z = torch.tensor([[-2.,.3],[1.,2.]])
    d = Normal(torch.zeros_like(z),torch.ones_like(z))
    expected = (d.log_prob(z)-TanhTransform().log_abs_det_jacobian(z,z.tanh())).sum(-1)
    torch.testing.assert_close(ActorCritic.log_prob(d,z),expected)
    assert torch.isfinite(ActorCritic.log_prob(d,torch.tensor([[-40.,40.],[10.,-10.]]))).all()


@pytest.mark.parametrize('mode',['shared','single'])
@pytest.mark.parametrize('barriers',[False,True])
def test_end_to_end_rollout_and_update_without_target_access(mode,barriers):
    env=make_env('stub',EnvConfig(n_dots=2,num_envs=3,img_size=16,max_steps=2,
                                 terminate_radius=None,use_barriers=barriers))
    env.ground_truth=lambda:(_ for _ in ()).throw(AssertionError('target leak'))
    trainer=PPOTrainer(env,PPOConfig(rollout_steps=4,minibatch_size=8,update_epochs=2,
                                    mode=mode,target_kl=0,learning_rate=1e-3))
    before={k:v.clone() for k,v in trainer.policies.state_dict().items()}
    batch,episodes=trainer.collect()
    assert len(episodes)==6 # 3 devices, 2 truncated episodes each
    assert all(x['episode_step']==2 for x in episodes)
    assert all(x['n_csd']==3 for x in episodes)
    for key,b in batch.items():
        expected=12 if mode=='single' or key=='barrier' else 24
        assert len(b['target'])==expected
        assert not b['target'].requires_grad
        assert torch.all((b['target']>=0)&(b['target']<=1))
    metrics=trainer.update(batch)
    assert all(m['updates']>0 for m in metrics.values())
    assert any(not torch.equal(v,before[k]) for k,v in trainer.policies.state_dict().items())
    a=trainer.act(trainer.obs)
    assert a['plunger'].shape==(3,2) and a['barrier'].shape==(3,1)
    assert all(np.isfinite(v).all() and (np.abs(v)<=1).all() for v in a.values())


def test_gamma_zero_critic_fits_fixed_immediate_returns():
    env=make_env('stub',EnvConfig(n_dots=2,num_envs=4,img_size=16,use_barriers=False))
    trainer=PPOTrainer(env,PPOConfig(rollout_steps=2,update_epochs=2,minibatch_size=64,
                                    target_kl=0,learning_rate=1e-3))
    b=trainer.collect()[0]['plunger']
    p=trainer.policies['plunger']
    with torch.no_grad(): initial=((p(b['image'],b['voltage'])[1]-b['target'])**2).mean().item()
    # Isolate value fitting from actor loss to check immediate-target regression.
    opt=torch.optim.Adam(p.parameters(),lr=1e-3)
    for _ in range(100):
        loss=((p(b['image'],b['voltage'])[1]-b['target'])**2).mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad(): final=((p(b['image'],b['voltage'])[1]-b['target'])**2).mean().item()
    assert final < initial*.5


def test_checkpoint_roundtrip(tmp_path):
    cfg=EnvConfig(n_dots=2,num_envs=2,img_size=16,use_barriers=False)
    t=PPOTrainer(make_env('stub',cfg),PPOConfig(seed=5))
    before=t.act(t.obs)
    path=tmp_path/'policy.pt';t.save(path)
    other=PPOTrainer(make_env('stub',cfg),PPOConfig(seed=11))
    other.load(path)
    after=other.act(t.obs)
    for key in before: np.testing.assert_array_equal(before[key],after[key])


def test_policy_evaluates_a_different_batch_size():
    cfg=EnvConfig(n_dots=2,num_envs=2,img_size=16)
    t=PPOTrainer(make_env('stub',cfg))
    evaluation=make_env('stub',EnvConfig(n_dots=2,num_envs=7,img_size=16))
    a=t.act(evaluation.reset(seed=99))
    assert a['plunger'].shape==(7,2) and a['barrier'].shape==(7,1)
    evaluation.step(a)


def test_fixed_image_normalization_preserves_level_and_small_noise():
    p=ActorCritic(2,1,1)
    captured=[]
    handle=p.encoder[0].register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
    low=torch.full((1,2,16,16),.2)
    high=low+.5
    perturb=torch.zeros_like(low);perturb[0,0,0,0]=.003
    p(low,torch.zeros(1,1));p(high,torch.zeros(1,1));p(low+perturb,torch.zeros(1,1))
    handle.remove()
    torch.testing.assert_close(captured[1]-captured[0],torch.full_like(low,.5/.35))
    assert (captured[2]-captured[0]).abs().max()<.01


@pytest.mark.parametrize('n',[2,4])
def test_plunger_scan_axes_are_aligned_to_controlled_gate(n):
    env=make_env('stub',EnvConfig(n_dots=n,num_envs=1,img_size=16))
    env.plunger_images_canonical=False  # emulate legacy raw-scan contract
    t=PPOTrainer(env,PPOConfig(canonical_images=True))
    obs=env.reset(5)
    # Asymmetric synthetic scan: independent of targets or simulator internals.
    raw=np.arange(256,dtype=np.float32).reshape(16,16)
    for i in range(n):
        obs['plunger_img'][0,i,0]=raw
        obs['plunger_img'][0,i,1]=raw+1000
    actual=t._inputs(obs)['plunger'][0].cpu().numpy()
    np.testing.assert_array_equal(actual[0,0],raw)
    np.testing.assert_array_equal(actual[0,1],raw+1000)
    np.testing.assert_array_equal(actual[-1,0],raw.T)
    np.testing.assert_array_equal(actual[-1,1],(raw+1000).T)
    if n>2:
        np.testing.assert_array_equal(actual[1,0],raw.T)
        np.testing.assert_array_equal(actual[1,1],raw+1000)
    # Caller observations must remain intact.
    np.testing.assert_array_equal(obs['plunger_img'][0,-1,0],raw)


def test_legacy_checkpoint_keeps_raw_scan_semantics(tmp_path):
    cfg=EnvConfig(n_dots=2,num_envs=1,img_size=16)
    t=PPOTrainer(make_env('stub',cfg),PPOConfig(canonical_images=False))
    path=tmp_path/'old.pt';t.save(path)
    state=torch.load(path,weights_only=True);del state['config']['canonical_images'];torch.save(state,path)
    fresh=PPOTrainer(make_env('stub',cfg))
    fresh.load(path)
    assert fresh.config.canonical_images is False
    for k,v in t.act(t.obs).items():
        np.testing.assert_array_equal(v,fresh.act(t.obs)[k])


def test_current_environment_images_are_not_transposed_twice():
    env=make_env('stub',EnvConfig(n_dots=4,num_envs=2,img_size=16))
    t=PPOTrainer(env)
    obs=env.reset(13)
    images,_=t._inputs(obs)['plunger']
    np.testing.assert_array_equal(images.cpu().numpy(),obs['plunger_img'].reshape(-1,2,16,16))
