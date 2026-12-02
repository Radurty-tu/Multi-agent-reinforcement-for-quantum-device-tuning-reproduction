import numpy as np
import pytest
import torch
from qadapt.env import EnvConfig,make_env
from qadapt.rl import PPOConfig,PPOTrainer
from qadapt.rl.recurrent import recurrent_outputs

@pytest.mark.parametrize('mode',['shared','single'])
@pytest.mark.parametrize('gamma',[0.,.9])
def test_sequence_replay_matches_rollout_and_updates_lstm(mode,gamma,tmp_path):
    cfg=EnvConfig(n_dots=2,num_envs=2,img_size=16,max_steps=2,autoreset=False,terminate_radius=None)
    t=PPOTrainer(make_env('stub',cfg),PPOConfig(recurrent=True,mode=mode,gamma=gamma,
        rollout_steps=5,minibatch_size=10,update_epochs=1,target_kl=0))
    t.env.ground_truth=lambda:(_ for _ in ()).throw(AssertionError('hidden target accessed'))
    batches,episodes=t.collect();assert len(episodes)==4
    for role,b in batches.items():
        streams=torch.arange(b['image'].shape[1]);p=t.policies[role]
        with torch.no_grad():
            ds,values=recurrent_outputs(p,b,streams)
            logp=torch.stack([p.log_prob(d,b['latent'][i]) for i,d in enumerate(ds)])
        torch.testing.assert_close(values,b['old_value'])
        torch.testing.assert_close(logp,b['logp'])
        assert b['boundary'][1].all() and b['boundary'][3].all()
        assert torch.isfinite(b['target']).all()
    p=next(iter(t.policies.values()));before=p.memory.weight_hh_l0.detach().clone()
    result=t.update(batches)
    assert all(v['updates']>0 for v in result.values())
    assert not torch.equal(before,p.memory.weight_hh_l0)
    # Checkpoint inference must restart at fresh state, not inherit training memory.
    path=tmp_path/'lstm.pt';t.save(path)
    other=PPOTrainer(make_env('stub',cfg),PPOConfig(recurrent=True,mode=mode));other.load(path)
    a=t.make_policy();b=other.make_policy()
    for _ in range(3):
        aa=a(t.obs);bb=b(t.obs)
        for k in aa:np.testing.assert_array_equal(aa[k],bb[k])


def test_recurrent_gradient_crosses_time_but_stops_at_episode_reset():
    cfg=EnvConfig(n_dots=2,num_envs=1,img_size=16,autoreset=False,max_steps=10)
    t=PPOTrainer(make_env('stub',cfg),PPOConfig(recurrent=True,rollout_steps=3))
    b=t.collect()[0]['plunger'];p=t.policies['plunger']
    for reset in (False,True):
        b['image']=b['image'].detach().clone().requires_grad_()
        b['boundary'][:]=False;b['boundary'][0]=reset
        _,v=recurrent_outputs(p,b,torch.arange(2))
        grad=torch.autograd.grad(v[-1].sum(),b['image'])[0]
        if reset:assert torch.count_nonzero(grad[0])==0
        else:assert grad[0].abs().sum()>0


def test_fresh_evaluation_state_is_independent_and_batch_change_rejected():
    t=PPOTrainer(make_env('stub',EnvConfig(n_dots=2,num_envs=2,img_size=16,autoreset=False)),PPOConfig(recurrent=True))
    first=t.make_policy();second=t.make_policy()
    a=first(t.obs);b=first(t.obs);fresh=second(t.obs)
    for k in a:np.testing.assert_array_equal(a[k],fresh[k])
    assert np.max(np.abs(a['plunger']-b['plunger']))>0
    changed=make_env('stub',EnvConfig(n_dots=2,num_envs=3,img_size=16)).reset()
    with pytest.raises(ValueError,match='batch changed'):first(changed)
    assert t.make_policy()(changed)['plunger'].shape==(3,2)

def test_repeated_evaluations_start_fresh_without_changing_training_memory():
    from qadapt.evaluation import evaluate_policy
    t=PPOTrainer(make_env('stub',EnvConfig(n_dots=2,num_envs=2,img_size=16,autoreset=False)),
        PPOConfig(recurrent=True,rollout_steps=2))
    t.collect()
    saved={k:tuple(v.clone() for v in state) for k,state in t.recurrent_states.items()}
    kwargs=dict(env_kind='stub',n_dots=2,trials=3,max_steps=4,img_size=16,seed=89)
    a=evaluate_policy(t.make_policy(),**kwargs)
    b=evaluate_policy(t.make_policy(),**kwargs)
    assert a==b
    for k,state in t.recurrent_states.items():
        for before,after in zip(saved[k],state):torch.testing.assert_close(before,after,rtol=0,atol=0)
