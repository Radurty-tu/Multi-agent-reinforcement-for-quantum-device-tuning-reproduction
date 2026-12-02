# Classical baselines and PPO implementation

These components implement stages 2 and 3 of the independent reproduction. They
operate on the stage 0 environment contract; testing on the stub verifies software
behavior only. It does not reproduce quantum-device results.

## Classical methods

```python
from qadapt.env import EnvConfig, make_env
from qadapt.baselines import run_search

env = make_env("stub", EnvConfig(n_dots=2, num_envs=1,
    max_steps=100, terminate_radius=None, autoreset=False))
result = run_search(env, method="nelder-mead", budget=100, seed=42)
# Other methods: "random", "lbfgs", "bo"
```

Each query evaluates the current mean shaped reward over active agents. This is
**reward-oracle access**, not a measurement-derived laboratory objective. Neither
the target voltage vector nor `ground_truth()` is supplied to the optimizer.
Historical score and distances are logged only. With barriers disabled, fixed
barrier rewards are excluded from the objective.

Every query, including every finite-difference probe, calls `step` once. The hard
query budget cannot be exceeded even mid-gradient. Every query costs N-1 CSDs,
plus N-1 for reset. Optimizers may stop before spending the budget; this is reported
as `queries_used`. Disable autoreset and convergence termination so all proposals
are evaluated on the same device. Configuration checks reject device-switching
settings. The current methods operate on one device at a time; multi-trial runners
must instantiate/reset with explicit recorded seeds.

Independent choices: L-BFGS-B uses a 0.01 normalized-voltage finite difference;
Nelder-Mead uses bounded SciPy optimization; BO uses a fixed isotropic RBF kernel
(length scale 0.5), standardized targets, noise variance 1e-4, and expected
improvement (exploration offset 0.01) over 1024 candidates. These are engineering
choices, not the paper's unspecified exact baseline settings. GP hyperparameters
are not optimized. Observed reward noise may limit finite-difference performance.

## PPO

```python
from qadapt.env import EnvConfig, make_env
from qadapt.rl import PPOConfig, PPOTrainer

env = make_env("stub", EnvConfig(n_dots=2, num_envs=32, use_barriers=False))
trainer = PPOTrainer(env, PPOConfig(device="cpu", seed=42))
report = trainer.train_iteration()
trainer.save("policy.pt")
# trainer.load("policy.pt") loads weights; optimizer=True restores optimizer too.
actions = trainer.act(env.reset(seed=123), deterministic=True)
```

`mode="shared"` shares an actor-critic across all plunger agents and another across
barrier agents. With physical actions and no virtualization this is the IPPO
comparison. `mode="single"` uses all CSD channels and active voltages in one
actor-critic with a joint multidimensional action. Its input/action sizes depend
on array length. The single-agent reward is the mean over active agents.

Gamma and lambda default to zero. The discount ablation uses gamma=0.9;
lambda defaults to 0 as in paper Table 4 and can be set explicitly. Nonzero
gamma requires `EnvConfig(autoreset=False)`: final-state values are computed
before masked resets, time limits bootstrap, and true terminations do not.
GAE propagation stops across both kinds of episode boundary. At gamma=0,
value targets remain exactly the immediate rewards. Rollouts handle both automatic resets and explicit masked
resets. Terminal reward/info remain attached to the completed transition.

The PPO defaults use paper Table 4's learning rate 3e-5, minibatch size 2048,
10 optimization epochs, ratio clip 0.2, entropy coefficient 0.01, value coefficient
0.5, gradient clip 40 and target KL 0.01. Rollout size is a local compute choice:
32 vector steps, yielding `32 * B * agents_of_role` samples per shared policy.
This differs from the paper's nominal batch size 16384 unless configured to match.

Independent choices: 16/32-channel convolutional encoder, 4x4 adaptive pooling,
16-dimensional voltage projection and 128-dimensional shared hidden layer;
fixed sensor-unit image scaling `(image - 0.65) / 0.35`; rollout-wide standardized advantages;
Adam; MSE critic loss; minibatch KL early stopping. A Gaussian in latent space is
mapped through tanh to bounded voltages. PPO log probabilities include the change
of variables correction, so policy ratios describe the actual sampled actions.
Entropy regularization uses the latent Gaussian entropy, an approximation to
bounded-action entropy. Log standard deviations are clamped to [-5, 2]. They are learned state-independent parameters, an explicit simplification relative to the paper's reference to predicted log standard deviations. Rollout images stay on the selected device; large vector batches increase device-memory use.

Checkpoint files contain model, optimizer and configuration data. Environment,
RNG and current observation state are not saved, so loading is a warm start,
not an exact resume. Shared weights can be loaded across array sizes; joint
single-agent weights require matching sizes. No target information is an actor
or critic input. Report deterministic held-out evaluation separately from noisy
training returns before making performance claims.

## Reproducible baseline trials

```bash
python -m qadapt.baselines.benchmark --kind qarray --dots 2 4 --seeds 0 1 2 \
  --budget 20 --img-size 24 --output experiments/example-baselines
python -m qadapt.baselines.plot experiments/example-baselines
```

The output directory must be new. Each trial is saved immediately; configuration
records package versions, command, source hashes and whether source changed during
execution. Summary success rates use current all-agent convergence flags, never
historical score. The plot contrasts per-agent historical score with the best
simultaneous-state score. Three seeds and 20 queries are development settings;
these small runs do not establish a reliable method ranking. Plotting additionally
requires Matplotlib.

For matched devices against RL validation/evaluation, replace `--seeds` with
`--eval-protocol --eval-trials 100 --eval-seed 0`. This calls the shared evaluation
seed helper; use the same dot count, image size, barrier setting, seed, and trial
count as the policy evaluation. Repeated checkpoint-selection evaluations are
validation; use a separate untouched seed block for a final reported test.

## Shared-policy scan geometry

The environment contract from commit 1280352 supplies plunger images with each
agent's own gate on rows. The current trainer passes these images through without
transposing them again. Barrier and joint-agent raw-CSD inputs are unchanged.
This alignment is an explicit geometry choice where the paper does not specify
orientation handling. It uses no hidden target or device information.

`PPOConfig.canonical_images=True` records the model's REQUIRED input convention.
Old checkpoints without this field load as False (raw scans). For legacy models
only, the trainer reverses the environment's orientation so their input semantics
remain unchanged. A raw-scan legacy environment can declare
`plunger_images_canonical=False`; otherwise the current canonical contract is
assumed. Conversion is applied only when provided and required orientations differ.
Both legacy roundtrip and no-double-transposition tests cover this compatibility.

## Reward coordinates

The baseline suite accepts `--reward-mode gate` (legacy default) or `--reward-mode dot`.
The selected mode is passed to the environment and saved in every run record.
All algorithms optimize the current mean shaped reward provided by that mode.
The corrected device-coordinate study uses `dot` for both learned and classical
controllers; historical gate-mode runs remain separate diagnostics.
Physical-voltage convergence criteria remain unchanged, so successful convergence
can be compared without conflating the two reward definitions. Changes of objective
do not establish any empirical method advantage until the results are measured.

## Isolated trainer ablations (pending integration)

`--gamma 0.9 --gae-lambda 0` enables the discount ablation; gamma/lambda default to
zero as in the paper. Nonzero gamma forces training `autoreset=False`, so the
collector values final observations before resetting. True termination removes
bootstrap; time truncation retains it, while both stop GAE across episode boundaries.

`--critic centralized` selects MAPPO-style centralized training with unchanged local
actors. Each role critic receives the concatenation of all active agents' image
observations and voltages, plus the evaluated agent's one-hot index. It does not
receive targets or device parameters. A separate CNN/value head processes this joint
input; network widths and agent-index encoding are independent implementation choices.
Actor inference uses only that agent's original local observations. These central
critic checkpoints require the training array size when loaded (the concatenated
input has fixed width); the default shared local-critic model retains size transfer.
The single-agent control already has joint observations and rejects this extra option.

`--encoder nature` uses our heavier residual CNN (32/64 channels, three residual
blocks); the paper calls its alternative a ResNet-style "Nature CNN" but supplies
no layers. We follow the residual description rather than claim this is the Atari
Nature-DQN network. `--encoder transformer` uses a 4-pixel patch projection,
resampling to a 4×4 token grid, learned positions, two vanilla Transformer layers
(64 dimensions, four heads, feed-forward width128), mean pooling, and no dropout.
Both reuse the local voltage projection and actor/value heads. These are explicit
independent designs, not recovered author architectures.

`--recurrent` inserts a 128-unit single-layer LSTM after the image/voltage features.
The default backbone is retained for the LSTM row. Training preserves complete
rollout sequences: independent env-agent streams are shuffled, time is not, and
backpropagation spans the rollout (truncated at rollout and episode boundaries).
Stored initial states are detached; both hidden and cell states reset per finished
environment. Time-limit bootstrap evaluates the final observation with the correct
pre-reset memory. As usual for truncated recurrent PPO, rollout initial states were
produced by the behaviour policy and are held fixed over update epochs (no burn-in).
The LSTM ablation uses a local critic; combining it with the centralized critic is
rejected rather than silently changing the requested ablation.

Use `trainer.make_policy()` ONCE per evaluation invocation. Each returned callable
owns fresh inference memory independent of training and other evaluations. It must
receive a constant batch of ongoing trials; start another callable for new episodes.
Train/evaluate entry points do this automatically. Recurrent `trainer.act` maintains
its own state for interactive use; it is not the evaluation-reset interface.


For classical comparisons in the full-gate setting, use the baseline runner's
`--tunnel-coupling` flag and omit `--no-barriers`. Both the suite configuration and
each saved trial's environment configuration record this physics choice. The default
remains off, preserving the existing plunger-only Phase C command and its source
version. Full-gate classical and learned runs must use the same physics, image size,
reward mode, test device seeds, and acquisition budget; report them separately from
the plunger-only diagnostic.
