# QADAPT (arXiv 2607.09422) — what the paper pins down vs. what we must choose

Source checked: arXiv TeX source of v1 (https://arxiv.org/src/2607.09422), read 2026-11-30.
All items below are from the TeX unless marked otherwise.

## Pinned by the paper

| Item | Value | Where |
|---|---|---|
| Simulator | QArray (constant-capacitance model), open regime only | §3.1, §5.3 |
| Agents | 2N−1 (N plungers + N−1 barriers), 1D chain | §3.1 |
| Obs | CNN(CSDs gate participates in) ‖ linear proj of normalized voltage in [−1,1] | §3.3 |
| CSD stacking | edge plunger: 1 CSD duplicated to 2 ch; inner plunger: 2 CSDs stacked; barrier: CSD of its two neighbouring plungers | §3.3 |
| Action | normalized absolute voltage in [−1,1], deterministic transitions | §3.1 |
| Virtualization | f_virt CNN predicts gate→dot capacitances (up to 2 neighbours) → Kalman filter → Φ_t; Δv_p = Φ_t⁻¹ Δu_p | §3.2, App. A |
| Kalman form | linear-Gaussian, y_t = H_t c + ν_t, ν_t ~ N(0,R_t); information-form update | App. A (l.686–706) |
| Sharing | one actor/critic for all plungers, one for all barriers | §3.3 |
| Learner | PPO, γ=0, λ=0, A = r − V(o), critic on local obs only | §3.4 |
| PPO hparams | batch 16384, minibatch 2048, 10 epochs, lr 3e-5, grad clip 40, clip 0.2, ent 0.01, vf 0.5, KL target 0.01, log-std clip (−5,2) | Table 4 |
| Train setup | 4 dots, ~150 epochs (early stopping), best-epoch checkpoint used | Table 1, App. D |
| Sim params | full ranges in Table 2 (capacitances, noise, T, tunnel coupling) | App. B |
| Gym params | plunger range 80–100, barrier range 20–30, scan size 3–4, white-noise radii, reward distances (zero@40, half@1.0, barrier zero@6.0) | Table 3 |
| Eval | 100 trials; convergence = all agents within 2/5/10% of own tuning range within 100 steps; μ_steps over converged runs | Table 1 |
| Score (Fig 3) | 1 − Σ normalized best-so-far distance / N, vs number of CSD acquisitions | §4 |
| Step | 1 step = acquire all N−1 neighbour CSDs, update Φ, apply actions | App. C |

## NOT in the paper text (must choose or get from code)

1. **Reward formula.** Only "shaped, rescaled by hidden lever arm and tuning range, in [0,1]" + Table 3 distances. **Chosen:** log-shaped r(d) hitting exactly r(1.0)=0.5, r(40)=0 (plunger) and r(1.0)=0.5, r(6)=0 (barrier; the 0.5 point is ours). See [interface.md](interface.md#rewards).
2. **"Scan size 3–4"** units/meaning (likely window width in transition-line spacings) and **CSD pixel resolution**.
3. **Episode length / termination** during training (only 100-step eval cap given).
4. **Network sizes**: CNN layers/channels, projection dim, head widths.
5. **f_virt training**: labels/data ("we explicitly provide such examples"), architecture.
6. **Kalman**: P_0, R_t, process noise, H_t construction.
7. **What is "modified" in PPO** (adaptive KL? per-type batches?).
8. **Number of parallel envs / total env steps**.
9. **Edge contrast reduction** implementation; **barrier reward target** (tunnel coupling target value).
10. **Target voltage v\*** computation (centre of the (1,1,…,1) region + tunnel-coupling target).

## Code availability

The paper's appendix links an anonymized repository (anonymous.4open.science, "rl-agent-for-qubit-array-tuning").
Decision (2026-11-30): that repository is **not consulted** at any point. This implementation is written
independently from the paper text alone; every gap listed above is filled with our own documented choice.
