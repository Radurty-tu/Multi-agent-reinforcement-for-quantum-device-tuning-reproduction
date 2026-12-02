"""Off-policy MARL baselines for paper Table 1: MADDPG and FACMAC (independent implementations).

The paper only names the algorithms (Lowe et al. 2017; Peng et al. 2021) and reports that both fail
(actor-gradient collapse / critic explosion). Our choices [ours], shared by both:
  * Decentralized deterministic actors, one per gate type (plunger / barrier), same inputs as the
    PPO agents: the agent's oriented CSD channels + its normalized voltage. Barrier images (1 ch)
    are repeated to 2 channels so all agents share one encoder layout.
  * gamma = 0 (the contextual-bandit formulation QADAPT uses), so critics regress immediate rewards
    and no target networks are needed. Replay buffer, Gaussian exploration noise with linear decay.
  * MADDPG: centralized critic per agent Q_i(o_i, a_i, mean_{j != i}[enc(o_j), a_j]), shared across
    agents with a role one-hot; trained on r_i. Mean pooling keeps it independent of array size.
    Actor loss: grad of Q_i w.r.t. agent i's own action only (other actions detached), as in MADDPG.
  * FACMAC: per-agent utilities Q_i(o_i, a_i) mixed by a monotonic hypernetwork mixer conditioned on
    the mean-pooled encoding of all agents: Q_tot = sum_i w_i(s) Q_i + b(s), w_i >= 0; trained on the
    team reward sum_i r_i; actors are updated through Q_tot with all agents' current actions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

IMG_SHIFT, IMG_SCALE = 0.65, 0.35


@dataclass
class OffPolicyConfig:
    algo: str = "maddpg"             # "maddpg" | "facmac"
    buffer_size: int = 50_000        # transitions (env steps)
    batch_size: int = 128
    warmup_steps: int = 2_000
    updates_per_step: int = 1        # gradient updates per vectorized env step
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    noise_start: float = 0.3
    noise_end: float = 0.05
    noise_decay_steps: int = 50_000
    grad_clip: float = 10.0
    device: str = "cpu"
    seed: int = 0


class Encoder(nn.Module):
    def __init__(self, out: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
                                 nn.Flatten(), nn.Linear(512, out - 16), nn.ReLU())
        self.v = nn.Sequential(nn.Linear(1, 16), nn.Tanh())

    def forward(self, img, v):
        return torch.cat([self.cnn((img - IMG_SHIFT) / IMG_SCALE), self.v(v)], dim=-1)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, img, v):
        return torch.tanh(self.head(self.enc(img, v)))


class AgentCritic(nn.Module):
    """Per-agent Q. ``pooled`` adds the mean of other agents' (encoding, action) for MADDPG."""

    def __init__(self, pooled: bool):
        super().__init__()
        self.pooled = pooled
        self.enc = Encoder()
        d = 128 + 1 + 2 + (129 if pooled else 0)
        self.head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 1))

    def encode(self, img, v):
        return self.enc(img, v)

    def forward(self, e, a, role, others=None):
        x = [e, a, role] + ([others] if self.pooled else [])
        return self.head(torch.cat(x, dim=-1)).squeeze(-1)


class Mixer(nn.Module):
    """Monotonic mixer: Q_tot = sum_i |w_i(s)| Q_i + b(s), s = mean of agent encodings."""

    def __init__(self, state_dim: int = 128):
        super().__init__()
        self.w = nn.Sequential(nn.Linear(state_dim + 128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.b = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, q, e, s):
        """q: (B, A), e: (B, A, 128) per-agent encodings, s: (B, 128)."""
        w = torch.abs(self.w(torch.cat([e, s[:, None].expand_as(e)], dim=-1))).squeeze(-1)
        return (w * q).sum(-1) + self.b(s).squeeze(-1)


def _agents(obs, use_barriers):
    """Stack all agents of all envs: img (B, A, 2, H, W), v (B, A, 1), role (B, A, 2)."""
    img, v = [obs["plunger_img"]], [obs["plunger_v"]]
    if use_barriers:
        img.append(np.repeat(obs["barrier_img"], 2, axis=2))
        v.append(obs["barrier_v"])
    img = np.concatenate(img, axis=1).astype(np.float16)
    v = np.concatenate(v, axis=1).astype(np.float32)[..., None]
    n_p = obs["plunger_v"].shape[1]
    role = np.zeros(v.shape[:2] + (2,), np.float32)
    role[:, :n_p, 0] = 1.0
    role[:, n_p:, 1] = 1.0
    return img, v, role


class OffPolicyTrainer:
    def __init__(self, env, config: OffPolicyConfig | None = None):
        self.env, self.c = env, config or OffPolicyConfig()
        c = self.c
        if c.algo not in ("maddpg", "facmac"):
            raise ValueError("algo must be maddpg or facmac")
        torch.manual_seed(c.seed)
        self.rng = np.random.default_rng(c.seed)
        self.n = env.n_dots
        self.use_barriers = env.config.use_barriers
        roles = ["plunger"] + (["barrier"] if self.use_barriers else [])
        self.actors = nn.ModuleDict({r: Actor() for r in roles}).to(c.device)
        self.critic = AgentCritic(pooled=c.algo == "maddpg").to(c.device)
        self.mixer = Mixer().to(c.device) if c.algo == "facmac" else None
        self.opt_actor = torch.optim.Adam(self.actors.parameters(), lr=c.actor_lr)
        critic_params = list(self.critic.parameters()) + (list(self.mixer.parameters()) if self.mixer else [])
        self.opt_critic = torch.optim.Adam(critic_params, lr=c.critic_lr)
        self.obs = env.reset(seed=c.seed)
        img, v, role = _agents(self.obs, self.use_barriers)
        A, H = img.shape[1], img.shape[-1]
        self.A = A
        cap = c.buffer_size
        self.buf = {"img": np.zeros((cap, A, 2, H, H), np.float16), "v": np.zeros((cap, A, 1), np.float32),
                    "a": np.zeros((cap, A, 1), np.float32), "r": np.zeros((cap, A), np.float32)}
        self.role = torch.as_tensor(role[0], device=c.device)          # (A, 2), same for every env
        self.ptr, self.size, self.env_steps, self.updates = 0, 0, 0, 0

    # ------------------------------------------------------------------ acting
    def _actor_out(self, img, v):
        """img (B, A, 2, H, W) tensor, v (B, A, 1) -> actions (B, A, 1)."""
        B = img.shape[0]
        out, n_p = [], self.n
        out.append(self.actors["plunger"](img[:, :n_p].flatten(0, 1).float(), v[:, :n_p].flatten(0, 1)).view(B, n_p, 1))
        if self.use_barriers:
            nb = self.A - n_p
            out.append(self.actors["barrier"](img[:, n_p:].flatten(0, 1).float(),
                                              v[:, n_p:].flatten(0, 1)).view(B, nb, 1))
        return torch.cat(out, dim=1)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True):
        img, v, _ = _agents(obs, self.use_barriers)
        dev = self.c.device
        a = self._actor_out(torch.as_tensor(img, device=dev), torch.as_tensor(v, device=dev)).cpu().numpy()[..., 0]
        if not deterministic:
            frac = min(1.0, self.env_steps / max(1, self.c.noise_decay_steps))
            sigma = self.c.noise_start + frac * (self.c.noise_end - self.c.noise_start)
            a = np.clip(a + sigma * self.rng.standard_normal(a.shape), -1, 1)
        acts = {"plunger": a[:, :self.n]}
        acts["barrier"] = a[:, self.n:] if self.use_barriers else obs["barrier_v"].copy()
        return acts

    # ------------------------------------------------------------------ data
    def collect_step(self):
        obs = self.obs
        if self.size < self.c.warmup_steps:              # uniform exploration during warm-up
            B = obs["plunger_v"].shape[0]
            acts = {"plunger": self.rng.uniform(-1, 1, (B, self.n)),
                    "barrier": self.rng.uniform(-1, 1, (B, self.n - 1)) if self.use_barriers
                    else obs["barrier_v"].copy()}
        else:
            acts = self.act(obs, deterministic=False)
        res = self.env.step(acts)
        img, v, _ = _agents(obs, self.use_barriers)
        a = acts["plunger"] if not self.use_barriers else np.concatenate([acts["plunger"], acts["barrier"]], 1)
        r = res.reward["plunger"] if not self.use_barriers else np.concatenate(
            [res.reward["plunger"], res.reward["barrier"]], 1)
        for b in range(len(v)):
            i = self.ptr
            self.buf["img"][i], self.buf["v"][i] = img[b], v[b]
            self.buf["a"][i, :, 0], self.buf["r"][i] = a[b], r[b]
            self.ptr = (self.ptr + 1) % self.c.buffer_size
            self.size = min(self.size + 1, self.c.buffer_size)
        self.env_steps += len(v)
        done = res.terminated | res.truncated
        episodes = [{k: np.asarray(val[i]).tolist() for k, val in res.info.items()} for i in np.flatnonzero(done)]
        self.obs = res.obs if self.env.config.autoreset or not done.any() else self.env.reset_done(done)
        return float(r.mean()), episodes

    # ------------------------------------------------------------------ learning
    def _q(self, img, v, a, others_a=None):
        """Per-agent Q values (B, A) and encodings (B, A, 128) for the given joint action.
        ``others_a`` (MADDPG actor loss) supplies the actions used in the other-agents pool, so the
        caller can detach them: each agent's actor is then differentiated only through its own Q_i
        and its own action, as in MADDPG."""
        B, A = v.shape[:2]
        e = self.critic.encode(img.flatten(0, 1).float(), v.flatten(0, 1)).view(B, A, -1)
        role = self.role[None].expand(B, A, 2)
        others = None
        if self.critic.pooled:
            ea = torch.cat([e, a if others_a is None else others_a], dim=-1)
            others = (ea.sum(1, keepdim=True) - ea) / max(1, A - 1)
            others = others.flatten(0, 1)
        q = self.critic(e.flatten(0, 1), a.flatten(0, 1), role.flatten(0, 1), others).view(B, A)
        return q, e

    def update(self):
        c, dev = self.c, self.c.device
        idx = self.rng.integers(0, self.size, c.batch_size)
        img = torch.as_tensor(self.buf["img"][idx], device=dev)
        v = torch.as_tensor(self.buf["v"][idx], device=dev)
        a = torch.as_tensor(self.buf["a"][idx], device=dev)
        r = torch.as_tensor(self.buf["r"][idx], device=dev)
        # critic: gamma = 0 -> regress immediate rewards
        q, e = self._q(img, v, a)
        if self.mixer is None:
            critic_loss = F.mse_loss(q, r)
        else:
            critic_loss = F.mse_loss(self.mixer(q, e, e.mean(1)), r.sum(-1))
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        cgn = nn.utils.clip_grad_norm_(list(self.critic.parameters()) + (list(self.mixer.parameters()) if self.mixer else []), c.grad_clip)
        self.opt_critic.step()
        # actors: maximize Q with all agents' current actions (centralized policy gradient)
        a_new = self._actor_out(img, v)
        # MADDPG: other agents' actions enter Q_i as fixed inputs (detached); FACMAC: joint gradient
        q_new, e_new = self._q(img, v, a_new, others_a=a_new.detach() if self.mixer is None else None)
        actor_obj = q_new.mean() if self.mixer is None else self.mixer(q_new, e_new, e_new.mean(1)).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        (-actor_obj).backward()
        agn = nn.utils.clip_grad_norm_(self.actors.parameters(), c.grad_clip)
        self.opt_actor.step()
        self.updates += 1
        return {"critic_loss": critic_loss.item(), "actor_obj": actor_obj.item(),
                "critic_grad_norm": float(cgn), "actor_grad_norm": float(agn)}

    def train_step(self):
        mean_r, episodes = self.collect_step()
        stats = []
        if self.size >= self.c.warmup_steps:
            for _ in range(self.c.updates_per_step):
                stats.append(self.update())
        return mean_r, episodes, stats

    def save(self, path):
        torch.save({"config": asdict(self.c), "n_dots": self.n, "use_barriers": self.use_barriers,
                    "actors": self.actors.state_dict(), "critic": self.critic.state_dict(),
                    "mixer": self.mixer.state_dict() if self.mixer else None,
                    "env_steps": self.env_steps}, path)

    def load(self, path):
        s = torch.load(path, map_location=self.c.device, weights_only=True)
        self.actors.load_state_dict(s["actors"])
        self.critic.load_state_dict(s["critic"])
        if self.mixer is not None and s["mixer"] is not None:
            self.mixer.load_state_dict(s["mixer"])
        self.env_steps = s["env_steps"]
