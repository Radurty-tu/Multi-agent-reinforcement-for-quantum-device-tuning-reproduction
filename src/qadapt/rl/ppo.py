"""Shared per-role PPO (IPPO without virtualization), plus a joint-agent control.

Gamma and lambda are zero: every target is the immediate per-agent reward.
Independent choices: CNN widths, tanh-bounded Gaussian actions, minibatch advantage
normalization over each rollout, and latent Gaussian entropy regularization.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


@dataclass
class PPOConfig:
    rollout_steps: int = 32
    minibatch_size: int = 2048
    update_epochs: int = 10
    learning_rate: float = 3e-5
    clip: float = .2
    entropy_coef: float = .01
    value_coef: float = .5
    max_grad_norm: float = 40.
    target_kl: float = .01
    mode: str = 'shared'  # shared per gate type or single joint agent
    device: str = 'cpu'
    seed: int = 0
    canonical_images: bool = True  # own voltage axis is the row axis for each plunger


class ActorCritic(nn.Module):
    def __init__(self, channels, voltage_dim, action_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(channels,16,3,padding=1),nn.ReLU(),
                                     nn.AvgPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),
                                     nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.voltage = nn.Sequential(nn.Linear(voltage_dim,16),nn.Tanh())
        self.features = nn.Sequential(nn.Linear(32*4*4+16,128),nn.Tanh())
        self.actor = nn.Linear(128,action_dim)
        self.critic = nn.Linear(128,1)
        self.log_std = nn.Parameter(torch.full((action_dim,),-.5))
        nn.init.orthogonal_(self.actor.weight,gain=.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, image, voltage):
        # Fixed sensor-unit scaling preserves flat scans and absolute intensity.
        image = (image - 0.65) / 0.35
        h = self.features(torch.cat([self.encoder(image),self.voltage(voltage)],dim=-1))
        return Normal(self.actor(h),self.log_std.clamp(-5,2).exp()),self.critic(h).squeeze(-1)

    @staticmethod
    def log_prob(dist, latent):
        # Stable log(1-tanh(z)^2); retain latent actions to avoid atanh at bounds.
        jacobian = 2*(math.log(2)-latent-F.softplus(-2*latent))
        return (dist.log_prob(latent)-jacobian).sum(-1)


class PPOTrainer:
    def __init__(self, env, config=None):
        self.env = env
        self.config = config or PPOConfig()
        c = self.config
        if c.mode not in ('shared','single'):
            raise ValueError('mode must be shared or single')
        if min(c.rollout_steps,c.minibatch_size,c.update_epochs)<1:
            raise ValueError('rollout, minibatch and epoch sizes must be positive')
        torch.manual_seed(c.seed)
        self.generator = torch.Generator(device=c.device).manual_seed(c.seed)
        self.n = env.n_dots
        self.use_barriers = env.config.use_barriers
        d = 2*self.n-1 if self.use_barriers else self.n
        specs = {'joint':(self.n-1,d,d)} if c.mode=='single' else {'plunger':(2,1,1)}
        if c.mode=='shared' and self.use_barriers:
            specs['barrier']=(1,1,1)
        self.policies = nn.ModuleDict({k:ActorCritic(*v) for k,v in specs.items()}).to(c.device)
        self.optimizers = {k:torch.optim.Adam(p.parameters(),lr=c.learning_rate) for k,p in self.policies.items()}
        self.obs = env.reset(seed=c.seed)
        self.iterations = 0

    def _inputs(self, obs):
        tensor = lambda x: torch.as_tensor(x,dtype=torch.float32,device=self.config.device)
        if self.config.mode=='single':
            v = np.concatenate([obs['plunger_v'],obs['barrier_v']],axis=-1) if self.use_barriers else obs['plunger_v']
            return {'joint':(tensor(obs['csd']),tensor(v))}
        result = {}
        for role in self.policies:
            images = obs[role+'_img']; volts = obs[role+'_v']
            # Current contract (1280352+) provides canonical scans. Only legacy
            # input/checkpoint conversion may require an involutive transpose.
            provided_canonical = getattr(self.env, 'plunger_images_canonical', True)
            if role == 'plunger' and self.config.canonical_images != provided_canonical:
                # Left pair: own gate is columns; right pair: own gate is rows.
                # Edge channels duplicate one pair and must share its orientation.
                images = images.copy()
                images[:, 1:, 0] = images[:, 1:, 0].swapaxes(-2, -1)
                images[:, -1, 1] = images[:, -1, 1].swapaxes(-2, -1)
            result[role]=(tensor(images.reshape(-1,*images.shape[2:])),tensor(volts.reshape(-1,1)))
        return result

    def _actions(self, samples, obs):
        b = obs['plunger_v'].shape[0]
        if self.config.mode=='single':
            x = samples['joint'].reshape(b,-1)
            return {'plunger':x[:,:self.n], 'barrier':x[:,self.n:] if self.use_barriers else obs['barrier_v'].copy()}
        return {'plunger':samples['plunger'].reshape(b,self.n),
                'barrier':samples['barrier'].reshape(b,self.n-1) if self.use_barriers else obs['barrier_v'].copy()}

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        samples = {}
        for role,(image,voltage) in self._inputs(obs).items():
            dist,_ = self.policies[role](image,voltage)
            z = dist.mean if deterministic else dist.sample()
            samples[role]=z.tanh().cpu().numpy()
        return self._actions(samples,obs)

    @torch.no_grad()
    def collect(self):
        data = {role:{k:[] for k in ('image','voltage','latent','logp','target')} for role in self.policies}
        episodes = []
        for _ in range(self.config.rollout_steps):
            obs = self.obs
            inputs = self._inputs(obs)
            samples = {}
            for role,(image,voltage) in inputs.items():
                dist,_ = self.policies[role](image,voltage)
                latent = dist.sample()
                samples[role]=latent.tanh().cpu().numpy()
                for key,value in [('image',image),('voltage',voltage),('latent',latent),
                                  ('logp',ActorCritic.log_prob(dist,latent))]:
                    # Snapshot inputs even if an env reuses backing arrays.
                    data[role][key].append(value.clone())
            res = self.env.step(self._actions(samples,obs))
            for role in self.policies:
                if role=='joint':
                    r = [res.reward['plunger']]
                    if self.use_barriers: r.append(res.reward['barrier'])
                    target = np.concatenate(r,axis=-1).mean(-1)
                else:
                    target = res.reward[role].reshape(-1)
                data[role]['target'].append(torch.as_tensor(target,device=self.config.device,dtype=torch.float32).clone())
            done = res.terminated | res.truncated
            for i in np.flatnonzero(done):
                episodes.append({k:np.asarray(v[i]).tolist() for k,v in res.info.items()})
            self.obs = self.env.reset_done(done) if done.any() and not self.env.config.autoreset else res.obs
        return {r:{k:torch.cat(v) for k,v in fields.items()} for r,fields in data.items()},episodes

    def update(self, batches):
        c = self.config
        metrics = {}
        for role,b in batches.items():
            policy = self.policies[role]
            with torch.no_grad():
                _,values = policy(b['image'],b['voltage'])
                adv = b['target']-values  # gamma=0: no bootstrap, GAE, or episode mixing
                adv = (adv-adv.mean())/adv.std(correction=0).clamp_min(1e-8)
            totals = []; stop = False
            for _ in range(c.update_epochs):
                order = torch.randperm(len(adv),device=c.device,generator=self.generator)
                for idx in order.split(c.minibatch_size):
                    dist,value = policy(b['image'][idx],b['voltage'][idx])
                    logp = ActorCritic.log_prob(dist,b['latent'][idx])
                    delta = logp-b['logp'][idx]
                    ratio = delta.exp()
                    kl = ((ratio-1)-delta).mean()
                    if c.target_kl and kl.detach().item()>c.target_kl:
                        stop=True;break
                    pg = -torch.minimum(ratio*adv[idx],ratio.clamp(1-c.clip,1+c.clip)*adv[idx]).mean()
                    vf = F.mse_loss(value,b['target'][idx])
                    entropy = dist.entropy().sum(-1).mean() # latent Gaussian entropy, documented choice
                    loss = pg+c.value_coef*vf-c.entropy_coef*entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite PPO loss')
                    opt = self.optimizers[role];opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(),c.max_grad_norm,error_if_nonfinite=True)
                    opt.step()
                    totals.append([pg.item(),vf.item(),entropy.item(),kl.detach().item()])
                if stop: break
            metrics[role]={'samples':len(adv),'updates':len(totals),'early_stop':stop,
                           'mean_reward':b['target'].mean().item()}
            if totals:
                metrics[role].update(zip(('policy_loss','value_loss','latent_entropy','approx_kl'),np.mean(totals,axis=0).tolist()))
        self.iterations += 1
        return metrics

    def train_iteration(self):
        batch,episodes = self.collect()
        return {'iteration':self.iterations+1,'optimization':self.update(batch),'episodes':episodes}

    def save(self,path):
        """Weights/optimizer checkpoint; environment state is not captured (no exact resume)."""
        torch.save({'config':asdict(self.config),'n_dots':self.n,'use_barriers':self.use_barriers,
                    'policies':self.policies.state_dict(),
                    'optimizers':{k:v.state_dict() for k,v in self.optimizers.items()},
                    'iterations':self.iterations},path)

    def load(self,path,optimizer=False):
        """Load our checkpoint; shared weights may transfer across dot counts.

        Optimizer restoration is optional; reset simulator/RNG state means this is
        a warm start, not an exact continuation of the saved trajectory.
        """
        state = torch.load(path,map_location=self.config.device,weights_only=True)
        if state['config']['mode'] != self.config.mode or state['use_barriers'] != self.use_barriers:
            raise ValueError('checkpoint policy mode/barrier roles differ')
        if self.config.mode=='single' and state['n_dots'] != self.n:
            raise ValueError('joint-agent checkpoint requires same dot count')
        # Old checkpoints predate geometric alignment; preserve their semantics.
        self.config.canonical_images = state['config'].get('canonical_images', False)
        self.policies.load_state_dict(state['policies'])
        if optimizer:
            for k,opt in self.optimizers.items(): opt.load_state_dict(state['optimizers'][k])
        self.iterations = state['iterations']
