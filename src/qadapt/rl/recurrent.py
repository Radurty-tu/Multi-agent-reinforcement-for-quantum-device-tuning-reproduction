"""Sequence-aware PPO collection and truncated backpropagation for the LSTM ablation."""
import numpy as np
import torch
from torch.nn import functional as F
from .gae import generalized_advantage


def zero_state(policy,streams,device):
    z=torch.zeros(1,streams,128,device=device)
    return z,z.clone()


def mask_state(state,done):
    keep=(~done).to(state[0].dtype)[None,:,None]
    return tuple(x*keep for x in state)


def make_recurrent_policy(trainer,deterministic=True):
    """Independent state per evaluation invocation; no shared training/eval memory."""
    states={}
    @torch.no_grad()
    def policy(obs):
        samples={}
        for role,(image,voltage) in trainer._inputs(obs).items():
            model=trainer.policies[role]
            if role not in states:
                states[role]=zero_state(model,len(image),trainer.config.device)
            if states[role][0].shape[1]!=len(image):
                raise ValueError('Recurrent evaluation batch changed; create a fresh policy')
            dist,_,states[role]=model.forward_step(image,voltage,states[role])
            samples[role]=(dist.mean if deterministic else dist.sample()).tanh().cpu().numpy()
        return trainer._actions(samples,obs)
    return policy


@torch.no_grad()
def collect_recurrent(trainer):
    c=trainer.config
    if trainer.env.config.autoreset:
        raise ValueError('Recurrent collection requires autoreset=False')
    fields=('image','voltage','latent','logp','reward','old_value','next_value','terminated','boundary')
    data={role:{k:[] for k in fields} for role in trainer.policies}
    if not hasattr(trainer,'recurrent_states'):
        trainer.recurrent_states={role:zero_state(p,len(trainer._inputs(trainer.obs)[role][0]),c.device)
            for role,p in trainer.policies.items()}
    initial={r:tuple(v.clone() for v in state) for r,state in trainer.recurrent_states.items()}
    episodes=[]
    for _ in range(c.rollout_steps):
        obs=trainer.obs;inputs=trainer._inputs(obs);samples={};after={}
        for role,(image,voltage) in inputs.items():
            dist,value,after[role]=trainer.policies[role].forward_step(image,voltage,trainer.recurrent_states[role])
            latent=dist.sample();samples[role]=latent.tanh().cpu().numpy()
            for key,v in [('image',image),('voltage',voltage),('latent',latent),
                          ('logp',trainer.policies[role].log_prob(dist,latent)),('old_value',value)]:
                data[role][key].append(v.clone())
        res=trainer.env.step(trainer._actions(samples,obs));done=res.terminated|res.truncated
        next_inputs=trainer._inputs(res.obs) if c.gamma>0 else None
        for role,p in trainer.policies.items():
            if role=='joint':
                rewards=[res.reward['plunger']]+([res.reward['barrier']] if trainer.use_barriers else [])
                reward=np.concatenate(rewards,axis=-1).mean(-1);agents=1
            else:
                reward=res.reward[role].reshape(-1);agents=trainer.n if role=='plunger' else trainer.n-1
            reward=torch.as_tensor(reward,device=c.device,dtype=torch.float32)
            boundary=torch.as_tensor(np.repeat(done,agents),device=c.device)
            next_value=p.forward_step(*next_inputs[role],after[role])[1] if next_inputs is not None else torch.zeros_like(reward)
            for key,v in [('reward',reward),('next_value',next_value),('boundary',boundary),
                          ('terminated',torch.as_tensor(np.repeat(res.terminated,agents),device=c.device))]:
                data[role][key].append(v.clone())
            trainer.recurrent_states[role]=mask_state(after[role],boundary)
        for i in np.flatnonzero(done):episodes.append({k:np.asarray(v[i]).tolist() for k,v in res.info.items()})
        trainer.obs=trainer.env.reset_done(done) if done.any() else res.obs
    batches={}
    for role,items in data.items():
        b={k:torch.stack(v) for k,v in items.items()}
        b['advantage'],b['target']=generalized_advantage(b['reward'],b['old_value'],b['next_value'],
            b['terminated'],b['boundary'],c.gamma,c.gae_lambda)
        b['initial_h'],b['initial_c']=initial[role]
        batches[role]=b
    return batches,episodes


def recurrent_outputs(policy,b,streams):
    state=(b['initial_h'][:,streams],b['initial_c'][:,streams])
    distributions=[];values=[]
    for t in range(len(b['image'])):
        dist,value,state=policy.forward_step(b['image'][t,streams],b['voltage'][t,streams],state)
        distributions.append(dist);values.append(value)
        state=mask_state(state,b['boundary'][t,streams])
    return distributions,torch.stack(values)


def update_recurrent(trainer,batches):
    c=trainer.config;metrics={}
    for role,b in batches.items():
        policy=trainer.policies[role]
        advantage=b['advantage'];advantage=(advantage-advantage.mean())/advantage.std(correction=0).clamp_min(1e-8)
        timesteps,streams=advantage.shape
        # Preserve time order; shuffle independent env-agent streams only.
        streams_per_batch=max(1,c.minibatch_size//timesteps)
        totals=[];stop=False
        for _ in range(c.update_epochs):
            order=torch.randperm(streams,device=c.device,generator=trainer.generator)
            for idx in order.split(streams_per_batch):
                dist,value=recurrent_outputs(policy,b,idx)
                logp=torch.stack([policy.log_prob(d,b['latent'][t,idx]) for t,d in enumerate(dist)])
                delta=logp-b['logp'][:,idx];ratio=delta.exp();kl=((ratio-1)-delta).mean()
                if c.target_kl and kl.detach().item()>c.target_kl:stop=True;break
                a=advantage[:,idx]
                pg=-torch.minimum(ratio*a,ratio.clamp(1-c.clip,1+c.clip)*a).mean()
                vf=F.mse_loss(value,b['target'][:,idx])
                entropy=torch.stack([d.entropy().sum(-1) for d in dist]).mean()
                loss=pg+c.value_coef*vf-c.entropy_coef*entropy
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite recurrent PPO loss')
                opt=trainer.optimizers[role];opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),c.max_grad_norm,error_if_nonfinite=True);opt.step()
                totals.append([pg.item(),vf.item(),entropy.item(),kl.detach().item()])
            if stop:break
        metrics[role]={'samples':timesteps*streams,'updates':len(totals),'early_stop':stop,
            'mean_reward':b['reward'].mean().item(),'mean_value_target':b['target'].mean().item()}
        if totals:metrics[role].update(zip(('policy_loss','value_loss','latent_entropy','approx_kl'),np.mean(totals,axis=0).tolist()))
    trainer.iterations+=1
    return metrics
