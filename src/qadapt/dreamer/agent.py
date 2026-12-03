"""Compact Dreamer-style model-based agent (paper's DreamerV3 baseline, Fig. 3).

THIS IS A COMPACT APPROXIMATION, NOT A FAITHFUL DreamerV3 REPLICA. It keeps DreamerV3's core
structure and several of its stabilizers, at a much smaller scale [ours where not stated]:
  * RSSM world model: GRU deterministic state (256) + 16 categorical latents x 16 classes with
    straight-through gradients and 1 % unimix; CNN encoder/decoder of all pair CSDs + voltages.
  * Heads: image + voltage reconstruction, reward and continue predictors; symlog targets with MSE
    (DreamerV3 uses two-hot symlog for reward/critic: simplified here).
  * KL balancing (dynamics 0.5 / representation 0.1) with 1-nat free bits (as DreamerV3).
  * Actor-critic trained purely in imagination (horizon 15), lambda-returns (gamma 0.99, lambda 0.95)
    bootstrapped from a slow EMA target critic (decay 0.98) with symlog values clamped to |5|,
    return normalization by the 5-95 % percentile range (as DreamerV3), entropy 3e-4, Gaussian
    tanh actor trained by backpropagation through the learned dynamics (continuous actions).
  * Single agent (as in the paper): observes all N-1 CSDs and all voltages, sets all gates; one
    environment step = one measurement cycle; reward = mean of the per-agent rewards.
Not implemented: two-hot critic, critic EMA regularizer, layer-norm/SiLU block details, large
replay ratios and model sizes used by DreamerV3.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

IMG_SHIFT, IMG_SCALE = 0.65, 0.35


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


@dataclass
class DreamerConfig:
    deter: int = 256
    stoch: int = 16
    classes: int = 16
    hidden: int = 256
    seq_len: int = 32
    batch: int = 16
    horizon: int = 15
    gamma: float = 0.99
    lam: float = 0.95
    model_lr: float = 3e-4
    actor_lr: float = 8e-5
    critic_lr: float = 8e-5
    entropy: float = 3e-4
    free_bits: float = 1.0
    buffer_steps: int = 50_000          # per-env-stream steps kept (total across envs)
    warmup_steps: int = 2_000
    updates_per_step: int = 4           # gradient updates per vector env step (replay ratio ~ 4*512/16 = 128)
    expl_noise: float = 0.0
    device: str = "cpu"
    seed: int = 0


class Encoder(nn.Module):
    def __init__(self, ch, vdim, out=512):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(ch, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(512 + vdim, out), nn.SiLU())

    def forward(self, img, v):
        return self.fc(torch.cat([self.cnn((img - IMG_SHIFT) / IMG_SCALE), v], -1))


class Decoder(nn.Module):
    def __init__(self, feat, ch, vdim, size):
        super().__init__()
        self.size, self.ch = size, ch
        self.fc = nn.Linear(feat, 128 * 4 * 4)
        self.deconv = nn.Sequential(nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(32, ch, 4, 2, 1))
        self.v = nn.Linear(feat, vdim)

    def forward(self, f):
        x = self.deconv(self.fc(f).view(-1, 128, 4, 4))
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return x, self.v(f)


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class RSSM(nn.Module):
    def __init__(self, c: DreamerConfig, embed, adim):
        super().__init__()
        self.c = c
        S = c.stoch * c.classes
        self.inp = nn.Sequential(nn.Linear(S + adim, c.hidden), nn.SiLU())
        self.gru = nn.GRUCell(c.hidden, c.deter)
        self.prior = mlp(c.deter, S, c.hidden)
        self.post = mlp(c.deter + embed, S, c.hidden)

    def _sample(self, logits, sample: bool = True):
        c = self.c
        logits = logits.view(*logits.shape[:-1], c.stoch, c.classes)
        probs = 0.99 * logits.softmax(-1) + 0.01 / c.classes           # 1 % unimix
        idx = torch.distributions.Categorical(probs=probs).sample() if sample else probs.argmax(-1)
        onehot = F.one_hot(idx, c.classes).float()
        st = onehot + probs - probs.detach()                            # straight-through
        return st.flatten(-2), probs

    def initial(self, B, device):
        return torch.zeros(B, self.c.deter, device=device), torch.zeros(B, self.c.stoch * self.c.classes, device=device)

    def img_step(self, h, z, a):
        h = self.gru(self.inp(torch.cat([z, a], -1)), h)
        z, probs = self._sample(self.prior(h))
        return h, z, probs

    def obs_step(self, h, z, a, e, sample: bool = True):
        h = self.gru(self.inp(torch.cat([z, a], -1)), h)
        _, prior_p = self._sample(self.prior(h), sample)
        z, post_p = self._sample(self.post(torch.cat([h, e], -1)), sample)
        return h, z, prior_p, post_p


class Actor(nn.Module):
    def __init__(self, feat, adim):
        super().__init__()
        self.net = mlp(feat, 2 * adim)

    def forward(self, f):
        mu, log_std = self.net(f).chunk(2, -1)
        std = F.softplus(log_std) + 0.05
        return torch.distributions.Normal(mu, std)


def _kl(p, q):
    """KL(p || q) for categorical probs (..., stoch, classes), summed over latents."""
    return (p * (torch.log(p) - torch.log(q))).sum(-1).sum(-1)


class DreamerAgent:
    def __init__(self, env, config: DreamerConfig | None = None):
        self.env, self.c = env, config or DreamerConfig()
        c, dev = self.c, self.c.device
        if env.config.terminate_radius is not None:
            # Convention [ours]: episodes only truncate. With autoreset, the observation after a
            # boundary belongs to the next episode, so the boundary transition's reward is masked;
            # genuine terminations would lose their supervision, hence they are disallowed.
            raise ValueError("DreamerAgent requires EnvConfig(terminate_radius=None)")
        if not env.config.autoreset:
            raise ValueError("DreamerAgent requires EnvConfig(autoreset=True)")
        torch.manual_seed(c.seed)
        self.rng = np.random.default_rng(c.seed)
        self.n = env.n_dots
        self.use_barriers = env.config.use_barriers
        self.adim = 2 * self.n - 1 if self.use_barriers else self.n
        self.ch, self.size = self.n - 1, env.config.img_size
        feat = c.deter + c.stoch * c.classes
        self.enc = Encoder(self.ch, self.adim).to(dev)
        self.rssm = RSSM(c, 512, self.adim).to(dev)
        self.dec = Decoder(feat, self.ch, self.adim, self.size).to(dev)
        self.reward_head = mlp(feat, 1).to(dev)
        self.cont_head = mlp(feat, 1).to(dev)
        self.actor = Actor(feat, self.adim).to(dev)
        self.critic = mlp(feat, 1).to(dev)
        # slow EMA target critic for bootstrapping (DreamerV3 uses a slow critic); without it the
        # lambda-return bootstraps from the critic being trained and diverged on QArray (NaN)
        self.critic_target = mlp(feat, 1).to(dev)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p_ in self.critic_target.parameters():
            p_.requires_grad_(False)
        wm = [self.enc, self.rssm, self.dec, self.reward_head, self.cont_head]
        self.wm_params = [p for m in wm for p in m.parameters()]
        self.opt_wm = torch.optim.Adam(self.wm_params, lr=c.model_lr, eps=1e-8)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=c.actor_lr, eps=1e-5)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=c.critic_lr, eps=1e-5)
        self.ret_scale = 1.0
        B = env.num_envs
        cap = max(c.buffer_steps // B, c.seq_len + 1)
        self.cap, self.B = cap, B
        self.buf = {"img": np.zeros((cap, B, self.ch, self.size, self.size), np.float16),
                    "v": np.zeros((cap, B, self.adim), np.float32), "a": np.zeros((cap, B, self.adim), np.float32),
                    "r": np.zeros((cap, B), np.float32), "first": np.zeros((cap, B), bool),
                    "cont": np.ones((cap, B), np.float32)}
        self.t, self.filled, self.env_steps, self.updates = 0, 0, 0, 0
        self.obs = env.reset(seed=c.seed)
        self._first = np.ones(B, bool)
        self._prev_a = np.zeros((B, self.adim), np.float32)
        self._state = None

    # ------------------------------------------------------------------ observation helpers
    def _v(self, obs):
        return np.concatenate([obs["plunger_v"], obs["barrier_v"]], 1) if self.use_barriers else obs["plunger_v"]

    def _to_actions(self, a, obs):
        return {"plunger": a[:, :self.n],
                "barrier": a[:, self.n:] if self.use_barriers else obs["barrier_v"].copy()}

    @torch.no_grad()
    def policy_step(self, obs, state, prev_a, first, explore):
        dev = self.c.device
        B = len(first)
        if state is None:
            state = self.rssm.initial(B, dev)
        h, z = state
        mask = torch.as_tensor(~first, device=dev, dtype=torch.float32)[:, None]
        h, z = h * mask, z * mask
        pa = torch.as_tensor(prev_a, device=dev) * mask
        e = self.enc(torch.as_tensor(obs["csd"], device=dev), torch.as_tensor(self._v(obs), device=dev))
        h, z, _, _ = self.rssm.obs_step(h, z, pa, e, sample=explore)   # evaluation: latent mode
        dist = self.actor(torch.cat([h, z], -1))
        a = torch.tanh(dist.sample() if explore else dist.mean)
        return a.cpu().numpy(), (h, z)

    # ------------------------------------------------------------------ data collection
    def collect_step(self):
        obs = self.obs
        if self.filled * self.B < self.c.warmup_steps:
            a = self.rng.uniform(-1, 1, (self.B, self.adim)).astype(np.float32)
            _, self._state = self.policy_step(obs, self._state, self._prev_a, self._first, True)
        else:
            a, self._state = self.policy_step(obs, self._state, self._prev_a, self._first, True)
        res = self.env.step(self._to_actions(a, obs))
        r = res.reward["plunger"]
        if self.use_barriers:
            r = np.concatenate([r, res.reward["barrier"]], 1)
        i = self.t
        self.buf["img"][i], self.buf["v"][i], self.buf["a"][i] = obs["csd"], self._v(obs), self._prev_a
        self.buf["first"][i] = self._first
        # reward / continue of the transition INTO the next observation are stored on the next row,
        # aligned with the RSSM feature that has seen that observation
        nxt = (i + 1) % self.cap
        self.buf["r"][nxt] = r.mean(1)
        self.buf["cont"][nxt] = (~res.terminated).astype(np.float32)
        self.t, self.filled = nxt, min(self.filled + 1, self.cap - 1)
        self.env_steps += self.B
        done = res.terminated | res.truncated
        self._prev_a = np.where(done[:, None], 0.0, a).astype(np.float32)
        self._first = done.copy()
        episodes = [{k: np.asarray(v[j]).tolist() for k, v in res.info.items()} for j in np.flatnonzero(done)]
        self.obs = res.obs
        return float(r.mean()), episodes

    # ------------------------------------------------------------------ learning
    def _batch(self):
        c, L = self.c, self.c.seq_len
        starts = self.rng.integers(0, self.filled - L, c.batch)
        envs = self.rng.integers(0, self.B, c.batch)
        # rows [s, s+L) in a ring buffer that is written at self.t: shift so data is contiguous
        base = (self.t - self.filled) % self.cap
        rows = (base + starts[:, None] + np.arange(L)[None]) % self.cap          # (batch, L)
        g = lambda k: torch.as_tensor(self.buf[k][rows, envs[:, None]], device=c.device)
        return {"img": g("img").float(), "v": g("v"), "a": g("a"), "first": g("first"),
                "r": g("r"), "cont": g("cont")}

    def update(self):
        c = self.c
        b = self._batch()
        Bt, L = b["v"].shape[:2]
        e = self.enc(b["img"].flatten(0, 1), b["v"].flatten(0, 1)).view(Bt, L, -1)
        h, z = self.rssm.initial(Bt, c.device)
        feats, priors, posts = [], [], []
        for t in range(L):
            m = (~b["first"][:, t]).float()[:, None]
            h, z, pr, po = self.rssm.obs_step(h * m, z * m, b["a"][:, t] * m, e[:, t])
            feats.append(torch.cat([h, z], -1)); priors.append(pr); posts.append(po)
        feat = torch.stack(feats, 1)
        prior, post = torch.stack(priors, 1), torch.stack(posts, 1)
        img_hat, v_hat = self.dec(feat.flatten(0, 1))
        # DreamerV3 sums the decoder loss over pixels (a per-pixel mean lets the KL terms dominate
        # and the latents collapse onto the prior; observed in development)
        target = ((b["img"] - IMG_SHIFT) / IMG_SCALE).flatten(0, 1)
        rec = ((img_hat - target) ** 2).sum((1, 2, 3)).mean() + ((v_hat - b["v"].flatten(0, 1)) ** 2).sum(-1).mean()
        # rows that start an episode carry the previous episode's terminal reward: mask them out
        valid = (~b["first"]).float()
        rew = ((self.reward_head(feat).squeeze(-1) - symlog(b["r"])) ** 2 * valid).sum() / valid.sum().clamp_min(1)
        cont = (F.binary_cross_entropy_with_logits(self.cont_head(feat).squeeze(-1), b["cont"], reduction="none")
                * valid).sum() / valid.sum().clamp_min(1)
        dyn = torch.clamp(_kl(post.detach(), prior), min=c.free_bits).mean()
        rep = torch.clamp(_kl(post, prior.detach()), min=c.free_bits).mean()
        wm_loss = rec + rew + cont + 0.5 * dyn + 0.1 * rep
        self.opt_wm.zero_grad(set_to_none=True)
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.wm_params, 1000.0)
        self.opt_wm.step()

        # ---- imagination from every posterior state
        h0, z0 = feat.detach().flatten(0, 1).split([c.deter, c.stoch * c.classes], -1)
        hs, zs, fs, ents = h0, z0, [torch.cat([h0, z0], -1)], []
        for _ in range(c.horizon):
            dist = self.actor(fs[-1])
            a = torch.tanh(dist.rsample())
            ents.append(dist.entropy().sum(-1))
            hs, zs, _ = self.rssm.img_step(hs, zs, a)
            fs.append(torch.cat([hs, zs], -1))
        f = torch.stack(fs, 0)                                     # (H+1, N, feat)
        r = symexp(self.reward_head(f[1:]).squeeze(-1))
        disc = c.gamma * torch.sigmoid(self.cont_head(f[1:]).squeeze(-1))
        # bounded symlog value from the slow critic: rewards in [0, 1] and gamma 0.99 bound true
        # returns by 100 = symexp(4.6), so clamp to |symlog v| <= 5
        v = symexp(self.critic_target(f).squeeze(-1).clamp(-5.0, 5.0))
        ret = [v[-1]]
        for t in reversed(range(c.horizon)):
            ret.append(r[t] + disc[t] * ((1 - c.lam) * v[t + 1] + c.lam * ret[-1]))
        ret = torch.stack(ret[::-1][:-1], 0)                       # (H, N)
        weight = torch.cumprod(torch.cat([torch.ones_like(disc[:1]), disc[:-1]], 0), 0).detach()
        lo, hi = torch.quantile(ret.detach().flatten(), torch.tensor([0.05, 0.95], device=ret.device))
        self.ret_scale = 0.99 * self.ret_scale + 0.01 * max(1.0, (hi - lo).item())
        actor_loss = -(weight * (ret - v[:-1].detach()) / self.ret_scale).mean() \
            - c.entropy * (weight * torch.stack(ents, 0)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward(inputs=list(self.actor.parameters()))
        nn.utils.clip_grad_norm_(self.actor.parameters(), 100.0)
        self.opt_actor.step()
        critic_loss = (weight * (self.critic(f[:-1].detach()).squeeze(-1) - symlog(ret.detach())) ** 2).mean()
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 100.0)
        self.opt_critic.step()
        with torch.no_grad():
            for pt, pc in zip(self.critic_target.parameters(), self.critic.parameters()):
                pt.mul_(0.98).add_(0.02 * pc)
        self.updates += 1
        return {"wm_loss": wm_loss.item(), "rec": rec.item(), "kl": dyn.item(), "reward_loss": rew.item(),
                "actor_loss": actor_loss.item(), "critic_loss": critic_loss.item()}

    def train_step(self):
        mean_r, episodes = self.collect_step()
        stats = []
        if self.filled * self.B >= self.c.warmup_steps and self.filled > self.c.seq_len + 1:
            for _ in range(self.c.updates_per_step):
                stats.append(self.update())
        return mean_r, episodes, stats

    # ------------------------------------------------------------------ evaluation / checkpoints
    def make_policy(self):
        """Fresh stateful deterministic policy for evaluate_policy (new latent state per evaluation)."""
        st = {"state": None, "prev": None, "first": None}

        def policy(obs):
            B = obs["plunger_v"].shape[0]
            if st["state"] is None:
                st["prev"], st["first"] = np.zeros((B, self.adim), np.float32), np.ones(B, bool)
            a, st["state"] = self.policy_step(obs, st["state"], st["prev"], st["first"], explore=False)
            st["prev"], st["first"] = a, np.zeros(B, bool)
            return self._to_actions(a, obs)
        return policy

    def modules(self):
        return {"enc": self.enc, "rssm": self.rssm, "dec": self.dec, "reward": self.reward_head,
                "cont": self.cont_head, "actor": self.actor, "critic": self.critic,
                "critic_target": self.critic_target}

    def save(self, path):
        torch.save({"dreamer_config": asdict(self.c), "n_dots": self.n, "use_barriers": self.use_barriers,
                    "img_size": self.size, "env_steps": self.env_steps,
                    "modules": {k: m.state_dict() for k, m in self.modules().items()}}, path)

    def load(self, path):
        s = torch.load(path, map_location=self.c.device, weights_only=True)
        for k, m in self.modules().items():
            m.load_state_dict(s["modules"][k])
        self.env_steps = s["env_steps"]
