import copy
import numpy as np
import pytest
import torch
from qadapt.env import EnvConfig, make_env
from qadapt.rl import PPOConfig, PPOTrainer

@pytest.mark.parametrize('barriers',[False,True])
@pytest.mark.parametrize('gamma',[0.,.9])
def test_central_critic_training_and_checkpoint(barriers,gamma,tmp_path):
    cfg=EnvConfig(n_dots=3,num_envs=2,img_size=16,max_steps=2,use_barriers=barriers,autoreset=False)
    env=make_env('stub',cfg)
    env.ground_truth=lambda:(_ for _ in ()).throw(AssertionError('hidden target accessed'))
    t=PPOTrainer(env,PPOConfig(critic='centralized',gamma=gamma,rollout_steps=3,minibatch_size=8,update_epochs=1,target_kl=0))
    batches,episodes=t.collect()
    assert len(episodes)==2
    for role,b in batches.items():
        agents=3 if role=='plunger' else 2
        assert b['central_image'].shape==(3*2*agents,6+(2 if barriers else 0),16,16)
        assert b['central_voltage'].shape[-1]==(5 if barriers else 3)+agents
        assert torch.isfinite(b['target']).all()
    before=t.policies['plunger'].central_head[-1].weight.detach().clone()
    result=t.update(batches)
    assert all(v['updates']>0 for v in result.values())
    assert not torch.equal(before,t.policies['plunger'].central_head[-1].weight)
    path=tmp_path/'mappo.pt';t.save(path)
    other=PPOTrainer(make_env('stub',cfg),PPOConfig(critic='centralized'))
    other.load(path)
    for key,value in t.act(t.obs).items():np.testing.assert_array_equal(value,other.act(t.obs)[key])

def test_global_observations_change_value_but_not_local_action():
    t=PPOTrainer(make_env('stub',EnvConfig(n_dots=3,num_envs=1,img_size=16)),PPOConfig(critic='centralized'))
    first=copy.deepcopy(t.obs);second=copy.deepcopy(first)
    second['plunger_v'][0,2]+=.4
    second['plunger_img'][0,2]+=.5
    p=t.policies['plunger']
    with torch.no_grad():
        d1,v1=p(*t._inputs(first)['plunger'],**t._central_inputs(first)['plunger'])
        d2,v2=p(*t._inputs(second)['plunger'],**t._central_inputs(second)['plunger'])
    torch.testing.assert_close(d1.mean[0],d2.mean[0],rtol=0,atol=0)
    assert not torch.equal(v1[0],v2[0])
    identity=t._central_inputs(first)['plunger']['central_voltage'][:,-3:]
    torch.testing.assert_close(identity,torch.eye(3))
