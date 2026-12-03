# Model-based baseline: compact Dreamer-style agent (paper's DreamerV3 row, Fig. 3)

Code: `src/qadapt/dreamer/agent.py`, `scripts/train_dreamer.py`. **This is a compact approximation
of DreamerV3, not a faithful replica** (the paper trains DreamerV3 for 0.5–2 M steps on 8×H100).

Kept from DreamerV3: RSSM world model (GRU 256 + 16×16 categorical latents, straight-through,
1 % unimix), decoder loss summed over pixels, KL balancing 0.5 / 0.1 with 1-nat free bits, symlog
reward targets, continue head, actor-critic trained purely in imagination (horizon 15, γ 0.99,
λ 0.95), return normalization by the 5–95 % percentile range, entropy 3e-4. Continuous actions
trained by backpropagation through the learned dynamics.

Simplified / omitted [ours]: symlog MSE instead of two-hot for reward and critic, no critic EMA
regularizer, small networks without DreamerV3's normalization details, replay ratio ~128,
reduced environment-step budget (stated with results). Single agent over all gates, observation =
all pair CSDs + all voltages, reward = mean per-agent reward, episodes only truncate.

Development note: with a per-pixel-mean reconstruction loss the latents collapsed onto the prior
(KL pinned at the free-bits floor) and nothing was learned; summing over pixels as DreamerV3 does
fixed it. Stub sanity check (2 dots, plungers only, 20k steps, 32 devices): best 3 / 12 / 31 %
convergence at 2 / 5 / 10 % vs centre floor 0 / 3 / 12 %; it learns, but far more slowly than the
model-free agents, consistent with the paper's finding that DreamerV3 is slower than QADAPT.

Conventions (after review):
* **Evaluation is deterministic:** actor mean and the *modal* posterior latent (no sampling), with
  a fresh recurrent state per evaluation (`make_policy()`); repeated evaluations are identical
  regardless of unrelated RNG state (tested).
* **Episodes only truncate** (`terminate_radius=None` is enforced). With autoreset, the observation
  after an episode boundary belongs to the next episode, so the boundary transition's reward is
  masked (1 of 50 transitions per episode); genuine terminations would lose supervision and are
  therefore disallowed rather than silently mishandled. Reward alignment is tested against the
  env's actual rewards.
* Budget 64k environment steps, matching the PPO runs.

**Divergence fix (stage 5).** The first QArray pilot (`s5d-dreamer-n4-s0`) diverged after ~4k steps:
the actor loss went to −∞ and the actor produced NaN. Our diagnostic explanation (not an isolated
causal test, since two changes were made together): the λ-returns bootstrapped from the critic being
trained, and the actor, which backpropagates through the imagined dynamics, steered into states
where that critic over-estimated. Fix (as in DreamerV3's slow critic): bootstrap from an EMA
target critic (decay 0.98) and clamp symlog values to |5| (rewards in [0, 1] and γ = 0.99 bound true
returns by 100). A 6k-step QArray check then stayed stable (critic loss ~5e-4). The pilot is rerun as
`s5d-dreamerv2-n4-s0`; the failed run is kept as evidence.
