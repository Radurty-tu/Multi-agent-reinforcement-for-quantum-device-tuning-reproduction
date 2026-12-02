import pytest
import torch
from qadapt.rl.gae import generalized_advantage
from qadapt.env import EnvConfig,make_env
from qadapt.rl import PPOConfig,PPOTrainer


def test_gae_bootstrap_and_recursion_known_solution():
    r=torch.tensor([[1.],[2.]]);v=torch.zeros_like(r);n=torch.tensor([[0.],[3.]])
    flags=torch.zeros_like(r,dtype=torch.bool)
    adv,target=generalized_advantage(r,v,n,flags,flags,.9,1.)
    torch.testing.assert_close(adv,torch.tensor([[5.23],[4.7]]))
    torch.testing.assert_close(target,adv)


def test_truncation_bootstraps_without_crossing_reset_boundary():
    r=torch.tensor([[1.],[2.]]);v=torch.zeros_like(r);n=torch.tensor([[10.],[0.]])
    term=torch.zeros_like(r,dtype=torch.bool);boundary=torch.tensor([[True],[False]])
    a,_=generalized_advantage(r,v,n,term,boundary,.9,1.)
    torch.testing.assert_close(a,torch.tensor([[10.],[2.]]))
    term[0]=True
    a,_=generalized_advantage(r,v,n,term,boundary,.9,1.)
    torch.testing.assert_close(a,torch.tensor([[1.],[2.]]))


def test_gamma_zero_keeps_immediate_targets_exact():
    r=torch.tensor([[.1,.2],[.3,.4]]);v=torch.ones_like(r)*3
    flags=torch.ones_like(r,dtype=torch.bool)
    a,target=generalized_advantage(r,v,v*100,flags,flags,0.,.95)
    assert torch.equal(target,r)
    torch.testing.assert_close(a,r-v)


def test_bootstrapped_collection_rejects_lost_final_observations():
    t=PPOTrainer(make_env('stub',EnvConfig(n_dots=2,num_envs=1,img_size=16)),PPOConfig(gamma=.9))
    with pytest.raises(ValueError,match='autoreset=False'):t.collect()


@pytest.mark.parametrize('terminated',[False,True])
def test_rollout_targets_distinguish_termination_and_time_limit(terminated):
    e=make_env('stub',EnvConfig(n_dots=2,num_envs=2,img_size=16,autoreset=False,max_steps=1,
                               terminate_radius=1. if terminated else None,use_barriers=False))
    t=PPOTrainer(e,PPOConfig(gamma=.9,gae_lambda=.95,rollout_steps=2,update_epochs=1,minibatch_size=8))
    p=t.policies['plunger']
    with torch.no_grad():p.critic.weight.zero_();p.critic.bias.fill_(5.)
    batches,episodes=t.collect();b=batches['plunger']
    assert len(episodes)==4
    torch.testing.assert_close(b['target'],b['reward']+(0 if terminated else 4.5))
    assert torch.all(b['boundary'])
    assert torch.all(b['terminated']) == terminated
