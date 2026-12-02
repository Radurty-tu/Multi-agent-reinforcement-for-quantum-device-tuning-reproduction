# Environment interface (stage 0 contract)

The contract between the simulator side (`qadapt.env`) and the learning side (`qadapt.rl`,
`qadapt.baselines`). The code source of truth is
[`src/qadapt/env/interface.py`](../src/qadapt/env/interface.py); `check_obs` / `check_step`
there enforce everything below, and `tests/test_env_interface.py` runs them.

## Construction

```python
from qadapt.env import make_env, EnvConfig

env = make_env("stub", EnvConfig(n_dots=4, num_envs=64, seed=0))  # "qarray" once stage 1 lands
obs = env.reset()
res = env.step({"plunger": p, "barrier": b})  # res.obs, res.reward, res.terminated, res.truncated, res.info
```

| `EnvConfig` field | default | meaning |
|---|---|---|
| `n_dots` | 4 | N dots → N plunger agents, N−1 barrier agents, N−1 pair CSDs per measurement cycle |
| `num_envs` | 8 | B independent devices, all arrays batched on axis 0 |
| `img_size` | 48 | H = W pixels per CSD (may change after stage-1 profiling) |
| `max_steps` | 100 | truncation horizon (paper's evaluation cap) |
| `terminate_radius` | 0.02 | terminate when every agent is within this fraction of its tuning range; `None` = never |
| `use_barriers` | True | if False, barriers are held at target, barrier actions ignored, barrier reward = 1 |
| `autoreset` | True | see below |
| `seed` | None | RNG seed; `reset(seed=...)` reseeds |

## Agents and observations

For an N-dot chain: plungers P0…P(N−1), barriers B0…B(N−2) (Bk sits between Pk and Pk+1).
CSD k is the scan obtained by sweeping plungers Pk (rows) and Pk+1 (columns).

Orientation matters because plunger weights are shared: without it, an edge plunger cannot tell
which image axis it controls, and in a 2-dot array both plungers would receive identical inputs
(found in review, fixed in the env).

| key | shape | dtype | content |
|---|---|---|---|
| `plunger_img` | (B, N, 2, H, W) | float32 | both channels oriented so the agent's **own gate is the row axis**: channel 0 = CSD i−1 (left pair) transposed, channel 1 = CSD i (right pair); edge plungers repeat their single oriented CSD in both channels (paper §3.3) |
| `plunger_v` | (B, N) | float32 | current normalized voltage in [−1, 1] |
| `barrier_img` | (B, N−1, 1, H, W) | float32 | CSD k for barrier k (its two neighbouring plungers) |
| `barrier_v` | (B, N−1) | float32 | current normalized voltage in [−1, 1] |
| `csd` | (B, N−1, H, W) | float32 | raw pair scans, for virtualization (stage 4) and logging; policies should use the `*_img` keys |

Images are not normalized beyond what the simulator produces. For the QArray env they are
absolute sensor units, about [0, 1.3] (see [simulator.md](simulator.md#what-the-images-look-like));
use a fixed affine normalization such as (x − 0.65) / 0.35. Do **not** standardize per image:
flat scans (empty dots) would turn tiny noise into full-scale structure. Per-agent tensors for a shared policy: reshape
`plunger_img` to (B·N, 2, H, W) and `plunger_v` to (B·N, 1).

## Actions

`{"plunger": (B, N), "barrier": (B, N−1)}`, absolute normalized target voltages in [−1, 1]
(paper: â_i = v_i^{t+1}); out-of-range values are clipped. Transitions are deterministic.
`reset()` must be called before the first `step()` (otherwise `RuntimeError`); wrong shapes or
non-finite values raise `ValueError`.
When virtualization exists (stage 4) it is a wrapper that maps agent actions from virtual
to physical coordinates; the base env always takes physical voltages.

## Rewards

`{"plunger": (B, N), "barrier": (B, N−1)}`, float32 in [0, 1], one per agent, for the state
reached by the action. Distance d is measured in simulator volts (one unit = one
transition-line spacing) times the agent's hidden lever arm, and mapped by
[`rewards.py`](../src/qadapt/env/rewards.py):

r(d) = clip(1 − log(1 + d/a) / log(1 + d₀/a), 0, 1)

| role | r = 0.5 at | r = 0 at | source |
|---|---|---|---|
| plunger | d = 1.0 | d = 40.0 | paper Table 3 |
| barrier | d = 1.0 (our choice) | d = 6.0 | paper Table 3 (zero point only) |

The log form is our choice; the paper only states the anchor distances.

**`reward_mode`** (EnvConfig). The paper does not give the per-agent distance. Two options:

* `"gate"` (default, used in the first stage-5 runs): d_i = |v_i − v_i*|, the agent's own gate
  voltage error. Each agent's reward then depends only on its own action, so there is no
  cross-talk interference to remove, and virtualization *adds* coupling.
* `"dot"`: d_i = |e_i| with e = R (v − v*), dot i's continuous-charge error in electrons
  (R = C_gd with plunger columns in simulator volts, unit diagonal, barrier columns in volts).
  This is the "local device-state error" of paper §3.2, which cross-talk couples and
  virtualization decouples, and it is what the agent's own CSDs actually show. Barrier rewards
  are unchanged. One electron ≈ one transition spacing, so the same anchors apply.

Convergence, `dist_frac` and `score` are always measured in gate voltages (paper Table 1). With γ = 0 the PPO
target is just this immediate reward.

## Episode end and auto-reset

* `terminated[b]`: every agent within `terminate_radius` of target after this step.
* `truncated[b]`: reached `max_steps` without terminating. Never both.
* `autoreset=True` (default): envs that ended are reset inside `step()`. Then
  `res.obs[b]` is the **first observation of the new episode** (the next actionable state),
  while `res.reward[b]` and `res.info[b]` describe the **finished episode's final step**.
  This is exact for γ = 0. For γ > 0 the terminal observation is not returned; treat
  truncation as terminal or use `autoreset=False`.
* In other words, on a done slot: `reward`, `terminated`/`truncated` and `info` belong to
  the transition that **ended** the episode; `obs` belongs to the **new** episode.
* `autoreset=False`: ended envs keep their state; call `env.reset_done(mask)` before the next
  `step()`. Only masked slots get a new device and a new measurement; other slots keep their
  previous observation unchanged and consume no randomness. Returns the full batched obs.

## Info (every step)

| key | shape | meaning |
|---|---|---|
| `dist_frac` | (B, 2N−1) | \|v − v\*\| / tuning range per agent, order [plungers…, barriers…] |
| `converged` | (B, 3) bool | all agents within 2 % / 5 % / 10 % (paper Table 1 radii) |
| `score` | (B,) | 1 − mean over agents of each agent's best-so-far `dist_frac` (paper Fig. 3 equation; minima are per agent, so it can reach 1 without any single fully tuned state) |
| `best_joint_dist` | (B,) | min over the episode of the mean current `dist_frac` (best simultaneous state) |
| `n_csd` | (B,) int | cumulative CSD acquisitions this episode; reset counts as one cycle (N−1) |
| `episode_step` | (B,) int | steps taken this episode |

`dist_frac`, `converged`, `score` and `best_joint_dist` use the hidden target. They are for
evaluation only and are never policy inputs. `converged` always refers to the current joint state.

**Classical baselines** optimise the **current-state** mean shaped reward (mean of
`reward["plunger"]` and `reward["barrier"]` for the voltages just applied), the same signal RL
trains on. This is reward-oracle access and is labelled so in results. They never use
`score` (it depends on query history) or target vectors. Every objective evaluation, including
finite-difference probes for L-BFGS, is one `step()` = N−1 CSDs, counted in `n_csd`.

## Gate ranges

`env.gate_ranges()` returns (B, 2N−1) tuning ranges in simulator volts. This is public instrument
metadata (the voltage limits an experimenter sets), used by the virtualization wrapper to convert
between normalized and physical units. It carries no target information.

## Ground truth

`env.ground_truth()` returns hidden simulator quantities (at least `target_v`, `lever_arm`,
`tuning_range`, each (B, 2N−1); the QArray env adds capacitance matrices for stage 4 labels).
Diagnostics and supervised labels only.

## Stub environment

`make_env("stub")` honours this exact contract without physics. Each pair CSD holds a Gaussian
blob whose position encodes the (target − current) offset of its two plungers, plus a faint
line for the barrier offset, so a working PPO should learn it quickly. No cross-talk, so it
cannot test virtualization. About 9,000 env-steps/s for 4 dots, 48 px, 256 envs on one CPU core.
