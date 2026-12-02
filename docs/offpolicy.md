# Off-policy baselines: MADDPG and FACMAC (Table 1 rows)

Code: `src/qadapt/offpolicy/marl.py`, `scripts/train_offpolicy.py`. Independent implementations;
the paper only names the algorithms and reports that both fail (MADDPG: actor-gradient collapse;
FACMAC: critic-gradient explosion; 500k environment steps).

All choices are **[ours]**:

* Decentralized deterministic actors, one per gate type, with the same inputs as the PPO agents
  (oriented CSD channels + own voltage; barrier images repeated to 2 channels). Absolute actions.
* γ = 0 (QADAPT's contextual-bandit framing): critics regress immediate rewards, no target networks.
* **MADDPG**: centralized per-agent critic Q_i(o_i, a_i, mean over other agents of [encoding, action]),
  shared across agents with a role one-hot. Mean pooling keeps it independent of array size.
* **FACMAC**: per-agent utilities mixed by a monotonic hypernetwork mixer conditioned on the mean
  agent encoding, trained on the team reward; actors updated through the mixed critic with all
  agents' current actions (centralized policy gradient).
* Replay buffer 50k transitions, batch 128, 2k uniform warm-up steps, Gaussian exploration noise
  0.3 → 0.05 over 50k steps, Adam (actor 3e-4, critic 1e-3), gradient clipping 10, 16 parallel envs.
* **Budget: 64k environment steps**, matching the PPO runs (500 iterations × 8 steps × 16 envs); paper: 500k.

Sanity check (stub env, 2 dots, plungers only, 20k steps, 32 validation devices): both reach
100 / 100 / 100 % convergence at 2 / 5 / 10 % (centre floor 0 / 3 / 12 %), so the implementations
learn when the task is easy. `scripts/evaluate.py` recognizes their checkpoints.
