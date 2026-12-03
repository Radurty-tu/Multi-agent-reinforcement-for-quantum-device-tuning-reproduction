# Results: independent reproduction of QADAPT (arXiv:2607.09422), quantum-dot experiments

This is a scaled-down reproduction, not a full replication: far smaller compute, a simulator of
our own construction around QArray, and several choices the paper leaves unspecified
([paper_gaps.md](paper_gaps.md)).

All numbers are from this repository's runs. Per-variant tables (mean ± population std over seeds,
steps to convergence, curves) and per-seed raw summaries (JSON, no checkpoints):

| study | best.pt (validation-selected) | last.pt |
|---|---|---|
| main study, setting P | [results_s5d.md](results_s5d.md) · [json](results_s5d.json) | [results_s5d_last.md](results_s5d_last.md) · [json](results_s5d_last.json) |
| γ = 0.9, MAPPO (setting P) | [results_s5e.md](results_s5e.md) · [json](results_s5e.json) | [results_s5e_last.md](results_s5e_last.md) · [json](results_s5e_last.json) |
| full gates, setting F | [results_s5f.md](results_s5f.md) · [json](results_s5f.json) | [results_s5f_last.md](results_s5f_last.md) · [json](results_s5f_last.json) |

Run configurations are in `experiments/plans/`. Heavy run folders and checkpoints are not
committed.

## Protocol

* **Simulator**: QArray constant-capacitance model, 4-dot chain, devices randomized per paper
  Table 2 ([simulator.md](simulator.md)). 32 × 32 px pair CSDs.
* **Setting P (main study)**: plunger agents only, barriers held at target.
* **Setting F (full gates)**: barriers active, tunnel-coupling broadening + asymmetric sensor
  (simulator.md).
* **Reward**: `--reward-mode dot`.
  * Each **plunger** agent is rewarded on its dot's continuous charge error, which includes
    cross-talk from all gates.
  * Each **barrier** agent (setting F) is rewarded on its own gate-voltage error.
  * See [interface.md](interface.md#rewards). The first diagnostic runs used a gate-voltage reward
    for plungers as well; see "Findings".
* **Budget**: 64 000 environment steps per run, 3 training seeds.
  * PPO: 500 iterations × 8 steps × 16 envs.
  * MADDPG / FACMAC / Dreamer-style: 64k steps.
  * Paper, for comparison: e.g. 150 epochs at batch 16384 on 8×H100.
* **Selection**:
  * `best.pt` is chosen on 32 validation devices (seed block 7).
  * Selection key: 5 % convergence, plus 0.001 × the final score as a tie-breaker.
* **Test**:
  * 100 held-out devices (seed block 23), 100 measurement cycles.
  * Reported for both `best.pt` and `last.pt`.
  * Convergence at r: all agents simultaneously within r of their target at some step
    (r = 2 / 5 / 10 % of each gate's tuning range, paper Table 1).
* **Seed spread**: population std over 3 seeds, descriptive only. One-seed rows (Dreamer-style,
  zero-shot) carry no uncertainty estimate.
* **Sanity floor**: a policy that ignores all measurements and sets every gate to mid-range.

## Table 1 analogue (setting P, 4 dots): convergence % at 2 / 5 / 10 %, mean of 3 seeds

| variant | ours, best.pt | ours, last.pt | paper (full gates) |
|---|---|---|---|
| QADAPT (f_virt CNN + Kalman virtualization) | 17.7 / 64.3 / 77.3 | 14.3 / 45.7 / 51.3 | 93 / 95 / 95 |
| w/o Kalman filter (latest CNN estimate) | 8.7 / 37.0 / 49.3 | 5.0 / 32.3 / 44.0 | 10 / 55 / 89 |
| QADAPT with γ = 0.9 (GAE, λ = 0) | 23.0 / 78.3 / 82.0 | 11.3 / 51.7 / 60.0 | 89 / 94 / 97 |
| IPPO (no virtualization) | 21.0 / 60.3 / 78.0 | 23.3 / 60.7 / 72.7 | 63 / 84 / 98 |
| MAPPO (centralized critic) | 22.3 / 64.7 / 78.3 | 22.3 / 64.7 / 78.3 | 78 / 90 / 95 |
| MADDPG | **66.3 / 96.0 / 100.0** | **78.7 / 93.3 / 97.0** | 1 / 2 / 5 |
| FACMAC | **57.3 / 84.7 / 96.0** | **59.3 / 83.3 / 90.0** | 0 / 0 / 1 |
| single-agent PPO | 0.0 / 0.0 / 1.0 | 0.0 / 0.0 / 0.0 | 0 / 1 / 6 |
| compact Dreamer-style agent (single agent, model-based; **1 seed**, approximation of DreamerV3) | 1.0 / 22.0 / 54.0 | 1.0 / 22.0 / 54.0 | Fig. 3 only |
| oracle virtualization (true cross-talk; ours, uses hidden info) | 20.7 / 54.7 / 74.7 | 20.0 / 47.3 / 67.0 | – |
| centre floor | 0 / 0 / 1 | (same) | – |
| Nature-CNN / LSTM / Transformer encoders | not run (trimmed for time) | | 91/98/100, 73/85/94, 3/26/61 |

Notes on the table:
* **best vs last can differ a lot.** Examples at 5 %: γ = 0.9 is 78.3 vs 51.7, and QADAPT 64.3 vs
  45.7. Validation-selected `best.pt` is the headline. `last.pt` shows the training was not
  monotone at this budget.
* **Seed spreads are large** for several rows: w/o Kalman 8.7 ± 9.6 / 37.0 ± 26.4 / 49.3 ± 35.2,
  and MADDPG 66.3 ± 19.3 at 2 %. Three seeds support descriptive comparisons only.
* **Identical best and last**: for MAPPO and the Dreamer-style agent, the final validation was the
  best, so `best.pt` and `last.pt` are the same checkpoint.
* **First Dreamer pilot**: it diverged and has no test result. It is listed as `dreamer` in
  results_s5d.md; v2 is `dreamerv2`.

## Fig. 3 analogue (setting P, 4 dots): learned agents vs classical optimizers, same 100 devices

| method (100-query budget, reward-oracle access) | conv. 2 / 5 / 10 % |
|---|---|
| Bayesian optimization (GP) | 0 / 10 / 34 |
| random search | 0 / 0 / 15 |
| L-BFGS (finite differences) | 0 / 0 / 3 |
| Nelder–Mead | 0 / 0 / 0 |
| IPPO / QADAPT (learned, 3-seed mean, best.pt) | 21.0 / 60.3 / 78.0 and 17.7 / 64.3 / 77.3 |

![classical vs learned](figures/s5c_classical_vs_learned.png)

**What each method sees:** classical optimizers query the current mean reward (a hidden-target
oracle); learned agents see only CSDs.

**Model-based baseline** (paper: DreamerV3):
* Our compact Dreamer-style approximation reaches 1 / 22 / 54 on the same devices (1 seed, 64k steps).
* Its validation convergence was still rising at the end of training (10 % radius 19 → 66 % over
  the last five validations), so it is undertrained at this budget. That is consistent with the
  paper's finding that DreamerV3 learns more slowly than QADAPT.
* A first pilot diverged (NaN). A slow target critic and bounded values were added together
  ([dreamer.md](dreamer.md)), so which change fixed it is not isolated. The failed run is kept
  as evidence.
* The v2 run was independently audited.

## Fig. 2d analogue: zero-shot transfer of the 4-dot policies (setting P, best.pt, one selected seed)

| trained on 4, evaluated on | IPPO | QADAPT | floor |
|---|---|---|---|
| 2 dots | 71 / 90 / 91 | 68 / 81 / 81 | 0 / 1 / 11 |
| 3 dots | 33 / 72 / 85 | 35 / 77 / 86 | 0 / 1 / 2 |
| 4 dots (trained size) | 13 / 55 / 80 | 12 / 66 / 84 | 0 / 0 / 1 |
| 6 dots | 2 / 35 / 69 | 0 / 39 / 71 | 0 / 0 / 0 |
| 8 dots | 0 / 19 / 59 | 0 / 25 / 71 | 0 / 0 / 0 |

* One checkpoint per method: the median-validation seed, chosen before any test file was read
  (`scripts/select_checkpoint.py`).
* These are single-checkpoint results with no seed spread.

## Fig. 2a–c analogue: cross-talk estimator

Details in [virtualization.md](virtualization.md).
* f_virt nearest-coupling error is well below the predict-the-mean baseline, and its
  uncertainties are calibrated.
* Kalman error falls 0.081 → 0.0095 over 40 cycles on a scripted approach (raw CNN: 0.0205).
* Second-nearest couplings are not identifiable.

Setting P vs setting F, **matched distance bins** (validation MAE of the two nearest-neighbour
couplings):

| bin (pair distance from target) | setting P | setting F |
|---|---|---|
| 0–2 sim V | 0.0285 / 0.0295 | 0.0529 / 0.0517 |
| 0–20 sim V | 0.0435 / 0.0452 | 0.0639 / 0.0645 |

The setting-F estimator is weaker, which is consistent with the asymmetric sensor.

## Setting F (full gates, 4 dots, 3 seeds)

| variant | conv. 2 / 5 / 10 %, best.pt | last.pt |
|---|---|---|
| IPPO | 0.0 / 0.0 / 2.3 | 0.0 / 0.0 / 1.3 |
| QADAPT | 0.0 / 0.3 / 2.0 | 0.0 / 0.3 / 1.3 |
| centre floor | 0.0 / 0.0 / 0.0 | (same) |
| classical, same 100 devices: BO / random / L-BFGS / Nelder–Mead | 0 / 1 / 6; 0 / 0 / 0; 0 / 0 / 0; 0 / 0 / 0 | – |

Zero-shot from setting-F `best.pt` (one selected seed each; the floor uses the same F devices):

| evaluated on | IPPO | QADAPT | floor |
|---|---|---|---|
| 2 dots | 1 / 13 / 21 | 3 / 3 / 13 | 0 / 1 / 3 |
| 3 dots | 0 / 0 / 6 | 0 / 0 / 5 | 0 / 0 / 0 |
| 6 dots | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 8 dots | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

* Transfer to 2 dots is above the floor but low, and nothing transfers beyond 3 dots.
* Other F rows were not run (trimmed for time): w/o Kalman, single, oracle, γ, MAPPO,
  off-policy, Dreamer, encoders.

## Findings

1. **What reproduces** (setting P only):
   * Multi-agent ≫ single-agent PPO.
   * Learned agents ≫ classical optimizers given a reward oracle.
   * Zero-shot transfer from 4 to 2–8 dots works well above floor.
   * Removing the Kalman filter hurts and destabilizes virtualization.
2. **What does not.** QADAPT has no consistent advantage over IPPO in our setup:
   * At `best.pt` it is slightly higher at 5 % (64.3 vs 60.3), lower at 2 % (17.7 vs 21.0), and
     about equal at 10 % (77.3 vs 78.0).
   * Oracle (true cross-talk) virtualization is not better either.
   * This *suggests* that cross-talk compensation is not the main bottleneck at our budget, but it
     doesn't prove it: function approximation, budget and the reward model all interact.
   * Hints that virtualization matters more for larger arrays (QADAPT 25 / 71 vs IPPO 19 / 59 at
     8 dots, 5 / 10 %) come from single checkpoints and are not established.
3. **Off-policy methods are best on average** (setting P):
   * MADDPG and FACMAC have the highest 3-seed means at every radius for both `best.pt` and
     `last.pt`, the opposite of the paper.
   * They are not best in every seed and radius. For example, one γ = 0.9 seed reaches 89 % at
     5 % (`best.pt`), above two of the three FACMAC seeds (71 % and 88 %).
   * Actor-input isolation was independently verified.
   * Our *hypothesis*, not tested by an ablation: the formulation is a contextual bandit (γ = 0),
     where replay with a deterministic actor and an immediate-reward critic is more
     sample-efficient than on-policy PPO at a 64k budget.
   * This is an observation about our implementations and budget, not a claim about the paper's
     code.
4. **Reward geometry matters.**
   * With a gate-voltage reward, each agent's reward depends only on its own action, so the
     paper's §3.2 argument for virtualization does not apply.
   * Gate-reward diagnostic runs showed IPPO ≈ QADAPT: 15 / 73 / 93 vs 14 / 73 / 91, 1 seed.
   * This supports the argument; it is not a proof that virtualization cannot help a learned
     policy under a gate reward.
   * The §3.2 argument needs a device-state reward, which the paper does not specify; we used one
     for the main study.
5. **Full-gate tuning fails in our simulator** for every method tried. The failure is
   *consistent with* an observability limit:
   * A CNN can read dot charge errors from a single CSD (R² 0.91) but barely the barrier offset
     (R² 0.03 in the base simulator, 0.18 with tunnel broadening + asymmetric sensor;
     `scripts/probe_observability.py`).
   * The probe uses 2-dot, single-CSD, near-target data. It is supporting evidence, not a causal
     proof of why the 4-dot sequential task fails.
   * Our barrier model is our own; the paper does not specify its barrier physics in enough
     detail to reproduce.
6. **Score metric.** In our simulator the Fig. 3-style score (mean normalized best distance) does
   not separate methods well: the do-nothing floor scores 0.86–0.93. Convergence at 2 / 5 % is the
   informative metric here. This is a statement about our setup, not about the paper's.

## Not run (trimmed for time by the user's decision)

* Encoder ablations: Nature-CNN, LSTM, Transformer (implemented and tested, not trained).
* All setting-F secondary rows.
* Dreamer at 2 / 6 dots, and multi-seed Dreamer.
* Setting-F classical baselines at 2 / 3 / 6 / 8 dots.
* DreamerV3 at the paper's scale.
* The superconducting-qubit appendix (out of scope).
