"""Shared per-role PPO (IPPO without virtualization), plus a joint-agent control.

Gamma and lambda default to zero; nonzero gamma uses final-state bootstrapping and GAE.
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

from .gae import generalized_advantage
from .encoders import NatureResNet, PatchTransformer
from .recurrent import collect_recurrent, update_recurrent, make_recurrent_policy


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
    recurrent: bool = False
    encoder: str = 'base'
    critic: str = 'local'  # centralized uses joint observations, actors remain local
    mode: str = 'shared'  # shared per gate type or single joint agent
    device: str = 'cpu'
    seed: int = 0
    gamma: float = 0.0
    gae_lambda: float = 0.0
    canonical_images: bool = True  # own voltage axis is the row axis for each plunger


class ActorCritic(nn.Module):
    def __init__(self, channels, voltage_dim, action_dim, central_spec=None, encoder="base", recurrent=False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(channels,16,3,padding=1),nn.ReLU(),
                                     nn.AvgPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),
                                     nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        encoder_dim = 32*4*4
        if encoder != 'base':
            self.encoder = {'nature':NatureResNet,'transformer':PatchTransformer}[encoder](channels)
            encoder_dim = self.encoder.output_dim
        self.voltage = nn.Sequential(nn.Linear(voltage_dim,16),nn.Tanh())
        self.features = nn.Sequential(nn.Linear(encoder_dim+16,128),nn.Tanh())
        self.memory = nn.LSTM(128,128,batch_first=False) if recurrent else None
        self.actor = nn.Linear(128,action_dim)
        self.critic = nn.Linear(128,1)
        self.central = None
        if central_spec is not None:
            image_channels, voltages = central_spec
            self.central = nn.Sequential(
                nn.Conv2d(image_channels,16,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
                nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
            self.central_head = nn.Sequential(nn.Linear(32*4*4+voltages,128),nn.Tanh(),nn.Linear(128,1))
        self.log_std = nn.Parameter(torch.full((action_dim,),-.5))
        nn.init.orthogonal_(self.actor.weight,gain=.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, image, voltage, central_image=None, central_voltage=None):
        # Fixed sensor-unit scaling preserves flat scans and absolute intensity.
        image = (image - 0.65) / 0.35
        h = self.features(torch.cat([self.encoder(image),self.voltage(voltage)],dim=-1))
        if self.memory is not None:
            h,_ = self.memory(h.unsqueeze(0))
            h = h.squeeze(0)
        if self.central is None:
            value = self.critic(h).squeeze(-1)
        elif central_image is None:
            # Actor-only inference needs no global observations.
            value = torch.zeros(h.shape[0],device=h.device,dtype=h.dtype)
        else:
            value = self.central_head(torch.cat([
                self.central((central_image-0.65)/0.35),central_voltage],dim=-1)).squeeze(-1)
        return Normal(self.actor(h),self.log_std.clamp(-5,2).exp()),value

    def forward_step(self, image, voltage, state):
        if self.memory is None:raise ValueError('forward_step requires an LSTM policy')
        h = self.features(torch.cat([self.encoder((image-0.65)/0.35),self.voltage(voltage)],dim=-1))
        h,state = self.memory(h.unsqueeze(0),state)
        h = h.squeeze(0)
        return Normal(self.actor(h),self.log_std.clamp(-5,2).exp()),self.critic(h).squeeze(-1),state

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
        if not (0 <= c.gamma <= 1 and 0 <= c.gae_lambda <= 1):
            raise ValueError('gamma and gae_lambda must be in [0,1]')
        if c.recurrent and c.critic!='local':
            raise ValueError('LSTM ablation uses the local critic')
        if c.encoder not in ('base','nature','transformer'):
            raise ValueError('unknown image encoder')
        if c.critic not in ('local','centralized'):
            raise ValueError('critic must be local or centralized')
        if c.mode=='single' and c.critic!='local':
            raise ValueError('single-agent already has joint observations; use local critic')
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
        central_channels = 2*self.n+(self.n-1 if self.use_barriers else 0)
        self.policies = nn.ModuleDict({k:ActorCritic(*v, central_spec=(central_channels,d+(self.n if k=='plunger' else self.n-1))
            if c.critic=='centralized' else None, encoder=c.encoder, recurrent=c.recurrent) for k,v in specs.items()}).to(c.device)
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

    def _central_inputs(self, obs):
        """Concatenate every active agent's visible images/voltages, never simulator truth.

        Append a one-hot agent index to obtain distinct values for each local actor.
        Images and voltages are repeated per agent in the same env-major order as rewards.
        """
        if self.config.critic != 'centralized':
            return {role:{} for role in self.policies}
        local = self._inputs(obs)
        batch = obs['plunger_v'].shape[0]
        images = torch.cat([x.reshape(batch,-1,*x.shape[-2:]) for x,_ in local.values()],dim=1)
        volts = torch.cat([v.reshape(batch,-1) for _,v in local.values()],dim=1)
        result = {}
        for role in self.policies:
            agents = self.n if role=='plunger' else self.n-1
            identity = torch.eye(agents,device=self.config.device).repeat(batch,1)
            result[role] = {'central_image':images.repeat_interleave(agents,dim=0),
                'central_voltage':torch.cat([volts.repeat_interleave(agents,dim=0),identity],dim=1)}
        return result

    def _actions(self, samples, obs):
        b = obs['plunger_v'].shape[0]
        if self.config.mode=='single':
            x = samples['joint'].reshape(b,-1)
            return {'plunger':x[:,:self.n], 'barrier':x[:,self.n:] if self.use_barriers else obs['barrier_v'].copy()}
        return {'plunger':samples['plunger'].reshape(b,self.n),
                'barrier':samples['barrier'].reshape(b,self.n-1) if self.use_barriers else obs['barrier_v'].copy()}

    def make_policy(self, deterministic=True):
        """Create a fresh evaluation policy, including independent LSTM state."""
        if self.config.recurrent:return make_recurrent_policy(self,deterministic)
        return lambda obs:self.act(obs,deterministic)

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        if self.config.recurrent:
            if not hasattr(self,'_inference_policy') or self._inference_deterministic!=deterministic:
                self._inference_policy=self.make_policy(deterministic)
                self._inference_deterministic=deterministic
            return self._inference_policy(obs)
        samples = {}
        for role,(image,voltage) in self._inputs(obs).items():
            dist,_ = self.policies[role](image,voltage)
            z = dist.mean if deterministic else dist.sample()
            samples[role]=z.tanh().cpu().numpy()
        return self._actions(samples,obs)

    @torch.no_grad()
    def collect(self):
        if self.config.recurrent:return collect_recurrent(self)
        if self.config.gamma > 0 and self.env.config.autoreset:
            raise ValueError('Bootstrapping requires autoreset=False so final observations remain available')
        fields = ('image','voltage','latent','logp','reward','old_value','next_value','terminated','boundary')
        if self.config.critic=='centralized':fields += ('central_image','central_voltage')
        data = {role:{k:[] for k in fields} for role in self.policies}
        episodes = []
        for _ in range(self.config.rollout_steps):
            obs = self.obs
            inputs = self._inputs(obs)
            central = self._central_inputs(obs)
            samples = {}
            for role,(image,voltage) in inputs.items():
                dist,value = self.policies[role](image,voltage,**central[role])
                for key,item in central[role].items():data[role][key].append(item.clone())
                latent = dist.sample()
                samples[role]=latent.tanh().cpu().numpy()
                for key,item in [('image',image),('voltage',voltage),('latent',latent),
                                 ('logp',ActorCritic.log_prob(dist,latent)),('old_value',value)]:
                    data[role][key].append(item.clone())
            res = self.env.step(self._actions(samples,obs))
            done = res.terminated | res.truncated
            # Value the FINAL states before resetting time-limited/converged slots.
            next_inputs = self._inputs(res.obs) if self.config.gamma > 0 else None
            next_central = self._central_inputs(res.obs) if next_inputs is not None else None
            for role in self.policies:
                if role=='joint':
                    r = [res.reward['plunger']]
                    if self.use_barriers: r.append(res.reward['barrier'])
                    reward = np.concatenate(r,axis=-1).mean(-1)
                    agents = 1
                else:
                    reward = res.reward[role].reshape(-1)
                    agents = self.n if role=='plunger' else self.n-1
                reward = torch.as_tensor(reward,device=self.config.device,dtype=torch.float32)
                next_value = self.policies[role](*next_inputs[role],**next_central[role])[1] if next_inputs is not None else torch.zeros_like(reward)
                data[role]['reward'].append(reward.clone())
                data[role]['next_value'].append(next_value.clone())
                data[role]['terminated'].append(torch.as_tensor(np.repeat(res.terminated,agents),device=self.config.device))
                data[role]['boundary'].append(torch.as_tensor(np.repeat(done,agents),device=self.config.device))
            for i in np.flatnonzero(done):
                episodes.append({k:np.asarray(v[i]).tolist() for k,v in res.info.items()})
            self.obs = self.env.reset_done(done) if done.any() and not self.env.config.autoreset else res.obs
        batches = {}
        for role,items in data.items():
            sequence = {k:torch.stack(v) for k,v in items.items()}
            advantage,target = generalized_advantage(sequence['reward'],sequence['old_value'],
                sequence['next_value'],sequence['terminated'],sequence['boundary'],
                self.config.gamma,self.config.gae_lambda)
            sequence.update(advantage=advantage,target=target)
            batches[role] = {k:v.flatten(0,1) for k,v in sequence.items()}
        return batches,episodes

    def update(self, batches):
        if self.config.recurrent:return update_recurrent(self,batches)
        c = self.config
        metrics = {}
        for role,b in batches.items():
            policy = self.policies[role]
            central = {k:b[k] for k in ('central_image','central_voltage') if k in b}
            with torch.no_grad():
                _,values = policy(b['image'],b['voltage'],**central)
                adv = b.get('advantage', b['target']-values)
                adv = (adv-adv.mean())/adv.std(correction=0).clamp_min(1e-8)
            totals = []; stop = False
            for _ in range(c.update_epochs):
                order = torch.randperm(len(adv),device=c.device,generator=self.generator)
                for idx in order.split(c.minibatch_size):
                    dist,value = policy(b['image'][idx],b['voltage'][idx],**{k:v[idx] for k,v in central.items()})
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
                           'mean_reward':b.get('reward',b['target']).mean().item(),
                           'mean_value_target':b['target'].mean().item()}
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
        if state['config'].get('recurrent',False) != self.config.recurrent:
            raise ValueError('checkpoint recurrent architecture differs')
        if state['config'].get('encoder','base') != self.config.encoder:
            raise ValueError('checkpoint image encoder differs')
        if state['config'].get('critic','local') != self.config.critic:
            raise ValueError('checkpoint critic architecture differs')
        if (self.config.mode=='single' or self.config.critic=='centralized') and state['n_dots'] != self.n:
            raise ValueError('joint-agent/central-critic checkpoint requires same dot count')
        # Old checkpoints predate geometric alignment; preserve their semantics.
        self.config.canonical_images = state['config'].get('canonical_images', False)
        self.policies.load_state_dict(state['policies'])
        if optimizer:
            for k,opt in self.optimizers.items(): opt.load_state_dict(state['optimizers'][k])
        self.iterations = state['iterations']
        for attr in ('recurrent_states','_inference_policy'):
            if hasattr(self,attr):delattr(self,attr)
