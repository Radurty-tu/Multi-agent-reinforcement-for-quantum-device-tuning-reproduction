import numpy as np
import pytest
import torch
from qadapt.env import EnvConfig,make_env
from qadapt.rl import PPOConfig,PPOTrainer

@pytest.mark.parametrize('encoder',['nature','transformer'])
@pytest.mark.parametrize('size',[16,32])
def test_backbone_learns_and_loads_without_hidden_state(encoder,size,tmp_path):
    cfg=EnvConfig(n_dots=2,num_envs=2,img_size=size,max_steps=2)
    trainer=PPOTrainer(make_env('stub',cfg),PPOConfig(encoder=encoder,rollout_steps=2,
        minibatch_size=8,update_epochs=1,target_kl=0))
    before={k:v.clone() for k,v in trainer.policies['plunger'].encoder.state_dict().items()}
    result=trainer.train_iteration()
    assert all(v['updates']>0 for v in result['optimization'].values())
    assert any(not torch.equal(v,before[k]) for k,v in trainer.policies['plunger'].encoder.state_dict().items())
    path=tmp_path/'model.pt';trainer.save(path)
    other=PPOTrainer(make_env('stub',cfg),PPOConfig(encoder=encoder));other.load(path)
    for key,value in trainer.act(trainer.obs).items():np.testing.assert_array_equal(value,other.act(trainer.obs)[key])
    # Shared encoders can infer on a different array size and batch size.
    larger=PPOTrainer(make_env('stub',EnvConfig(n_dots=3,num_envs=3,img_size=size)),PPOConfig(encoder=encoder))
    larger.load(path)
    assert larger.act(larger.obs)['plunger'].shape==(3,3)
