# Adaptive gate virtualization (stage 4)

Paper §3.2 / App. A: a CNN `f_virt` estimates plunger cross-talk from the charge stability
diagrams, a Kalman filter refines the estimate online, and agents act in virtual coordinates
Δv = Φ⁻¹ Δu. Code: `src/qadapt/virtualization/`. Tags as in [simulator.md](simulator.md):
**[paper]**, **[ours]**, **[simplified]**.

## What is estimated

The simulator's cross-talk matrix in simulator units, `crosstalk[i, j]` = effect of plunger j on
dot i relative to dot i's own lever arm (unit diagonal; [simulator.md](simulator.md#ground-truth-labels-for-stage-4-never-policy-input)).
Ideal virtual gates invert exactly this matrix. Entries up to second neighbours are estimated
[paper: "up to two neighbors away"]; further entries are taken as 0 [ours].

From pair CSD k (rows sweep P_k, columns P_{k+1}) `f_virt` predicts four couplings [ours]:
ct[k, k+1] and ct[k+1, k] (nearest; they set the slopes of the two dots' transition lines) and
ct[k+2, k], ct[k−1, k+1] (second nearest; only visible through faint lines of the outer dots).

## f_virt [ours: architecture, data, loss]

* 4-layer CNN on one raw pair CSD with fixed normalization (x − 0.65)/0.35, outputs a mean and
  log-variance per coupling. Trained with a masked Gaussian negative log-likelihood (2 MSE
  warm-up epochs), AdamW, 20 epochs.
* Data: 8 000 random 4-dot devices × 4 voltage settings × 3 pairs = 96 000 CSDs (validation:
  800 different devices). Plunger offsets from target: 50 % within ±3 V, 30 % within ±15 V,
  20 % within ±60 V (pure-noise scans included on purpose); barrier offsets ±8 V. ~90 s to generate.
* The paper says only that the CNN is trained on provided examples; labels and data are ours.

Validation, 32 px (`experiments/fvirt-h32-s0/metrics.json`), mean absolute error in simulator units:

| pair distance from target | nearest | second nearest |
|---|---|---|
| < 2 V | 0.029 | 0.075 |
| 2–5 V | 0.042 | 0.074 |
| 5–20 V | 0.060 | 0.075 |
| 30–50 V | 0.084 | 0.076 |
| > 50 V (pure noise) | 0.099 | 0.076 |
| predict-the-mean baseline | 0.103 | 0.075 |

Predicted uncertainties are calibrated (standardized error std 1.05; 1.0 is ideal). Nearest
couplings are learned well near the target; **second-nearest couplings are not learned at all**
(error equals the baseline). The paper also finds second-nearest estimates much weaker (Fig. 2b).

## Kalman filter

* Latent state: all couplings with |i − j| ∈ {1, 2}. Identity dynamics with process noise
  q = 1e-6 (couplings are static in our simulator) [paper: linear-Gaussian, information form;
  q value ours].
* Observation: each f_virt output observes one coupling directly; measurement noise R = the CNN's
  own predicted variance [ours: the paper does not give R_t]. Far-from-target scans therefore
  carry almost no weight automatically.
* Prior: mean and variance of the paper's sampling ranges in simulator units [ours].
* With selector observations the covariance stays diagonal, so the update is per-coupling
  inverse-variance averaging.

## Virtual actions [ours: delta reading]

Agents keep observing their physical voltage and outputting an absolute normalized voltage â_i.
The wrapper reads it as the intended change of the agent's *own dot*, Δu_i = â_i − v_i, and applies
Δv = Φ_norm⁻¹ Δu with Φ_norm = D⁻¹ Φ D (D = diag of plunger tuning ranges, public gate limits).
Results are clipped to the voltage range. Barriers are not virtualized [paper].

**Numerical guards [ours, added after review].** f_virt outputs are unbounded, so an absurd
estimate could make Φ singular (reproduced in review: all couplings = 1 on 2 dots). Estimates are
therefore clipped to the physical bounds of the paper's ranges (nearest ≤ 0.74, second nearest
≤ 0.32 in simulator units); for 2 dots this alone guarantees det Φ ≥ 0.45. If Φ_norm is still
numerically degenerate (condition number > 10⁴, or non-finite), that env uses Φ = I for the step
and `info["virt_fallback"]` records it. Genuine devices can be badly conditioned too: over 10 000
sampled devices the condition number has median 7 (4 dots) and p99 21, but reaches ~570 for rare
4–8-dot devices, so the threshold is set well above that. A unit test checks
that with the true Φ an agent's move changes only its own dot's charge.

Modes (`--virt` in `scripts/train.py`): `kalman` (QADAPT), `cnn` (ablation without Kalman filter:
latest CNN estimate only), `oracle` (true Φ, upper bound, uses hidden information), `identity`
(Φ = I, reproduces the plain env exactly; tested).

## Validation over episodes (analogue of paper Fig. 2a–c)

![Estimator curves](figures/estimator_curves_n4.png)

`python scripts/eval_virtualization.py experiments/fvirt-h32-s0/fvirt.pt --n-dots 4 --episodes 200`.
200 four-dot devices driven by a scripted approach to the target (15 % of the remaining distance
per step plus noise; a diagnostic driver that uses the hidden target, not a tuning method).

* **Nearest couplings:** Kalman error falls from 0.081 (step 0) to **0.0095** after 40 cycles
  (prior 0.104). Error and posterior uncertainty decrease together, as in the paper's Fig. 2a.
  The raw single-step CNN estimate ends at 0.0205, so filtering halves the error, which is what
  the paper's "w/o Kalman filter" ablation tests.
* **Second-nearest couplings:** error stays at the prior (0.075) because the images carry no
  usable information about them.
* **Limitation:** the posterior std keeps shrinking (to 0.014 for second nearest, 0.005 for
  nearest) while the errors do not follow fully, i.e. the filter becomes **overconfident**. The
  filter treats successive CNN errors on one device as independent, but they are partly
  systematic. Harmless for second-nearest entries (the estimate stays at the prior mean); a
  variance floor or larger process noise would fix it if it mattered.
