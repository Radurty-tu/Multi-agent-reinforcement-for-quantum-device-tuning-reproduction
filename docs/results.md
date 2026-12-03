# Results: independent reproduction of QADAPT (arXiv:2607.09422), quantum-dot experiments

All numbers are from this repository's runs. Per-variant tables with standard deviations and
curves: [results_s5d.md](results_s5d.md) (main study), [results_s5e.md](results_s5e.md) (γ = 0.9,
MAPPO), [results_s5f.md](results_s5f.md) (full gates). Run folders, protocol and hash files are
under `experiments/` (heavy checkpoints git-ignored).

## Protocol

* **Simulator**: QArray constant-capacitance model, 4-dot chain, devices randomized per paper
  Table 2 ([simulator.md](simulator.md)). 32 × 32 px pair CSDs.
* **Setting P (main study)**: plunger agents only, barriers held at target. **Setting F (full
  gates)**: barriers active, tunnel-coupling broadening + asymmetric sensor (simulator.md).
* **Reward**: device-state ("dot") reward, i.e. each dot's charge error ([interface.md](interface.md#rewards)).
  The first diagnostic runs used a gate-voltage reward; see "Findings".
* **Budget**: 64 000 environment steps per run (PPO: 500 iterations × 8 steps × 16 envs; MADDPG /
  FACMAC: 64k steps), 3 training seeds. Paper: e.g. 150 epochs at batch 16384 on 8×H100.
* **Selection / test**: `best.pt` chosen on 32 validation devices (seed block 7) by 5 % convergence;
  test on **100 held-out devices** (seed block 23), 100 measurement cycles, also reported for
  `last.pt`. Convergence at r: all agents simultaneously within r of their target at some step
  (r = 2 / 5 / 10 % of each gate's tuning range, paper Table 1).
* **Sanity floor**: a policy that ignores all measurements and sets every gate to mid-range.

## Table 1 analogue (setting P, 4 dots): convergence % at 2 / 5 / 10 %, mean of 3 seeds (best.pt)

| variant | ours | paper (full gates) |
|---|---|---|
| QADAPT (f_virt CNN + Kalman virtualization) | 18 / 64 / 77 | 93 / 95 / 95 |
| w/o Kalman filter (latest CNN estimate) | 9 / 37 / 49 | 10 / 55 / 89 |
| γ = 0.9 (GAE, λ = 0) | 23 / 78 / 82 | 89 / 94 / 97 |
| IPPO (no virtualization) | 21 / 60 / 78 | 63 / 84 / 98 |
| MAPPO (centralized critic) | 22 / 65 / 78 | 78 / 90 / 95 |
| MADDPG | **66 / 96 / 100** | 1 / 2 / 5 |
| FACMAC | **57 / 85 / 96** | 0 / 0 / 1 |
| single-agent PPO | 0 / 0 / 1 | 0 / 1 / 6 |
| compact Dreamer-style agent (single agent, model-based; 1 seed, approximation of DreamerV3) | 1 / 22 / 54 | Fig. 3 only |
| oracle virtualization (true cross-talk; ours, uses hidden info) | 21 / 55 / 75 | – |
| centre floor | 0 / 0 / 1 | – |
| Nature-CNN / LSTM / Transformer encoders | not run (trimmed for time) | 91/98/100, 73/85/94, 3/26/61 |

Seed standard deviations are large for several rows (e.g. w/o Kalman 9 ± 10 / 37 ± 26 / 49 ± 35);
see results_s5d.md. 3 seeds support descriptive comparisons only.

## Fig. 3 analogue (setting P, 4 dots): learned agents vs classical optimizers, same 100 devices

| method (100-query budget, reward-oracle access) | conv. 2 / 5 / 10 % |
|---|---|
| Bayesian optimization (GP) | 0 / 10 / 34 |
| random search | 0 / 0 / 15 |
| L-BFGS (finite differences) | 0 / 0 / 3 |
| Nelder–Mead | 0 / 0 / 0 |
| IPPO / QADAPT (learned, 3-seed mean) | 21 / 60 / 78 and 18 / 64 / 77 |

![classical vs learned](figures/s5c_classical_vs_learned.png)

Classical optimizers query the current mean reward (hidden-target oracle); learned agents see only
CSDs. Model-based baseline (paper: DreamerV3): our compact Dreamer-style approximation, 1 seed,
64k steps, reaches 1 / 22 / 54 on the same devices. Its validation convergence was still rising
at the end of training (10 % radius 19 → 66 % over the last five validations), so it is
undertrained at this budget, consistent with the paper's finding that DreamerV3 learns more slowly
than QADAPT. A first pilot diverged (NaN) and was fixed with a slow target critic
([dreamer.md](dreamer.md)); the failed run is kept as evidence.

## Fig. 2d analogue: zero-shot transfer of the 4-dot policies (setting P, validation-selected seed)

| trained on 4, evaluated on | IPPO | QADAPT | floor |
|---|---|---|---|
| 2 dots | 71 / 90 / 91 | 68 / 81 / 81 | 0 / 1 / 11 |
| 3 dots | 33 / 72 / 85 | 35 / 77 / 86 | 0 / 1 / 2 |
| 4 dots (trained size) | 13 / 55 / 80 | 12 / 66 / 84 | 0 / 0 / 1 |
| 6 dots | 2 / 35 / 69 | 0 / 39 / 71 | 0 / 0 / 0 |
| 8 dots | 0 / 19 / 59 | 0 / 25 / 71 | 0 / 0 / 0 |

One checkpoint per method (median validation seed; chosen before any test file was read).

## Fig. 2a–c analogue: cross-talk estimator

[virtualization.md](virtualization.md): f_virt nearest-coupling error 0.029 near target (baseline
0.103), calibrated uncertainties; Kalman error 0.081 → 0.0095 over 40 cycles on a scripted
approach (raw CNN 0.0205); second-nearest couplings not identifiable. In setting F the estimator
is weaker (0.064 near target) because of the asymmetric sensor.

## Setting F (full gates, 4 dots, 3 seeds)

| variant | conv. 2 / 5 / 10 % (best; last) |
|---|---|
| IPPO | 0 / 0 / 2; 0 / 0 / 1 |
| QADAPT | 0 / 0 / 2; 0 / 0 / 1 |
| centre floor | 0 / 0 / 0 |
| classical, same 100 devices: BO / random / L-BFGS / Nelder–Mead | 0 / 1 / 6; 0 / 0 / 0; 0 / 0 / 0; 0 / 0 / 0 |

Zero-shot from F checkpoints is also at floor level (best: IPPO 2 dots 1 / 13 / 21). Other F rows
(w/o Kalman, single, oracle, γ, MAPPO, off-policy, Dreamer, encoders) were not run (trimmed for time).

## Findings

1. **What reproduces.** Multi-agent ≫ single-agent PPO; learned agents ≫ classical optimizers;
   zero-shot transfer from 4 to 2–8 dots works well above floor; removing the Kalman filter hurts
   and destabilizes virtualization.
2. **What does not.** QADAPT is not better than IPPO in our setup, and *perfect* (oracle)
   virtualization is not better either, so cross-talk compensation is not the bottleneck here.
   Hints that it matters more for larger arrays (QADAPT 25 / 71 vs IPPO 19 / 59 at 8 dots, 5 / 10 %)
   come from single checkpoints and are not established.
3. **Off-policy methods win.** MADDPG and FACMAC are the best methods in our study across all three
   seeds, the opposite of the paper. Actor-input isolation was independently verified. Our
   formulation is a contextual bandit (γ = 0); replay with a deterministic actor and an
   immediate-reward critic appears far more sample-efficient than on-policy PPO at a 64k budget.
   This is an observation about our implementations and budget, not a claim about the paper's code.
4. **Reward geometry matters.** With a gate-voltage reward each agent's reward depends only on its
   own action, so virtualization cannot help (it adds coupling); gate-reward diagnostic runs showed
   IPPO ≈ QADAPT (15 / 73 / 93 vs 14 / 73 / 91, 1 seed). The paper's §3.2 argument needs a
   device-state reward, which the paper does not specify; we used it for the main study.
5. **Full-gate tuning fails in our simulator**, for every method tried, and the reason is measured:
   a CNN can read dot charge errors from a single CSD (R² 0.91) but barely the barrier offset
   (R² 0.03 base simulator, 0.18 with tunnel broadening + asymmetric sensor;
   `scripts/probe_observability.py`). Our barrier model is our own; the paper does not specify its
   barrier physics in enough detail to reproduce.
6. **Score metric.** The paper's Fig. 3 score (mean normalized distance) is weak: the do-nothing
   floor scores 0.86–0.93. Convergence at 2 / 5 % is the informative metric.

## Not run (trimmed for time by the user's decision)

Encoder ablations (Nature-CNN, LSTM, Transformer; implemented and tested, not trained), all F
secondary rows, Dreamer at 2 / 6 dots and multi-seed Dreamer, F classical at 2 / 3 / 6 / 8 dots,
DreamerV3 at the paper's scale, and the superconducting-qubit appendix (out of scope).
