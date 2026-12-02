# Simulated quantum-dot environment (stage 1)

`make_env("qarray", cfg)` implements the [interface](interface.md) on top of QArray's
constant-capacitance ground-state solver. Code: `src/qadapt/env/device.py` (device sampling,
physics, CSD rendering) and `src/qadapt/env/qarray_env.py` (batched environment).

Each item is tagged **[paper]** (taken from arXiv:2607.09422 Tables 2–3), **[ours]** (our
choice where the paper is silent) or **[simplified]** (the paper models it, we don't or do less).

## Device

A 1D chain of N dots with N plunger gates P0…P(N−1) and N−1 barrier gates B0…B(N−2)
(Bk between dots k and k+1). Re-sampled at every reset.

| quantity | value | tag |
|---|---|---|
| plunger lever arm C_gd(i,i) | U(0.95, 1.0) | [paper] |
| plunger→dot cross-talk, 1st / 2nd / 3rd neighbour | U(0.3,0.7) / U(0.01,0.3) / U(0,0.01) | [paper] |
| barrier→dot coupling, 1st / 2nd / 3rd neighbour | U(0.04,0.08) / U(0.01,0.03) / U(0.005,0.015) | [paper] |
| inter-dot capacitance, 2nd neighbour | U(0, 0.1) | [paper] |
| inter-dot capacitance, 1st neighbour | controlled by the barrier, see below; 0.12 at target (inside the paper's 0–0.2 range) | [ours] |
| dot→sensor coupling | U(0.035, 0.05) for the two dots of the scanned pair, ×0.3 per further dot | [paper] range, [ours] decay |
| Coulomb peak width | U(0.05, 0.4) | [paper] range 0–0.4, floor [ours] |
| telegraph noise: switch probability per pixel / amplitude | U(0, 0.01) / U(0, 0.012) | [paper] |
| latching probability, lead / inter-dot | U(0.2, 1.0) each | [paper] |
| temperature | 0 (not modelled) | [simplified] |
| barrier→sensor, barrier↔plunger and barrier↔barrier couplings | not modelled (no effect in a constant-capacitance model, or a constant offset during a scan) | [simplified] |
| maximum charge per dot | unbounded (solver), visually limited by contrast fading | [simplified] |

**Barriers [ours].** QArray has no tunnel coupling. We model the barrier's main visible effect:
opening barrier k increases the coupling between dots k and k+1, which separates the triple
points in the CSD (longer inter-dot transition line):

C_dd(k,k+1) = 0.12 · exp(κ_k (v_Bk − v*_Bk)),  κ_k ~ U(0.15, 0.30) per volt, clipped to [0.01, 0.40].

The target coupling 0.12 is the same for every device (the paper's "pre-defined target value"),
so the target barrier voltage v*_Bk is a hidden per-device quantity that agents must infer from the
images. Barriers also shift the dot potentials through the barrier→dot couplings (cross-talk).

## Units and target

* **Energy model.** QArray's open-regime energy is (n − C_gd v)ᵀ C⁻¹ (n − C_gd v) (C = Maxwell
  inter-dot matrix), so the centre of charge region n is the point where C_gd v = n, and the
  inter-dot capacitance only changes the *shape* of the regions (triple-point splitting).
* **Simulator volts [paper].** For plungers, v_qarray = s_i · v_sim with s_i = 1 / C_gd(i,i), i.e.
  voltages are rescaled by the hidden lever arm. Measured on 600 devices: one simulator volt is
  1.02 transition spacings (median; 10–90 % range 1.01–1.04), matching the paper's definition.
  Reward distances therefore use |Δv_sim| directly. Barrier voltages are used as is.
* **Target v\*.** Plungers: the centre of the (1,1,…,1) charge region with barriers at v*_B,
  i.e. the solution of C_gd,P (s ⊙ v_sim) = 1 − C_gd,B v*_B [ours]. Verified to give exactly one
  charge per dot on every sampled device. Barriers: v*_B as defined above.
* **Tuning ranges [paper].** Plunger range U(80, 100) simulator volts, barrier range U(20, 30).
  The target sits at a uniformly random fraction U(0.15, 0.85) of each range [ours]; the start
  voltage is uniform over the full range [ours]. Normalized voltage ±1 maps to the range ends.
  (A first version used U(0.3, 0.7); an untrained policy that just outputs the range centre then
  "converged" at the 10 % radius in ~40 % of trials, so we widened it and report the constant
  centre policy as a sanity floor in every evaluation.)

## Measurement (one CSD per neighbouring plunger pair)

* Window centred on the current (v_Pk, v_Pk+1), side length = scan size U(3, 4) simulator volts
  [paper], `img_size`² pixels [ours: 48]. Rows sweep Pk, columns sweep Pk+1 (columns are the fast
  scan axis). All other gates stay at their current values.
* Ground-state charges per pixel from QArray (`DotArray`, open regime, Rust solver).
* **Latching [ours implementation of paper's parameters].** Along the fast axis, when the ground
  state changes between consecutive pixels the device adopts it with probability p_lead (total
  charge changes) or p_inter (charge moves between dots); otherwise it keeps the previous charge
  state.
* **Sensor [ours].** Sensor potential x = 0.53 + Σ_j C_ds,j (n_j − n_j,centre) + telegraph noise,
  where 0.53 is the paper's optimal sensor occupancy and n_centre is the charge at the window
  centre (i.e. the sensor is assumed re-tuned for each scan). Signal = Σ_m Lorentzian(x − m − ½, width).
* **Distance-dependent degradation [ours interpretation of paper Table 3].** With d the larger
  distance of the two plungers from target (simulator volts), r₀ ~ U(20, 30), d_max ~ U(5, 10),
  d_total ~ U(30, 40):
  contrast = clip(1 − (d − r₀)/d_total, 0, 1), white-noise σ = 0.05 · clip((d − r₀)/d_max, 0, 1).
  Image = contrast · signal + σ · N(0, 1). Far from target the image becomes pure noise and the
  agent must rely on its voltage input.

## Rewards and metrics

Per [interface.md](interface.md#rewards): plunger distance d = |v_sim − v*_sim|, barrier distance
d = |v_B − v*_B|, both in simulator volts. `dist_frac` = |Δv| / tuning range.

## Ground truth (labels for stage 4, never policy input)

`ground_truth()` adds to the interface minimum:
`crosstalk` (B, N, N): C_gd,P scaled to simulator units, with ones on the diagonal by
construction. Ideal virtual gates invert exactly this matrix, so it is the label for the
virtualization stage. Also `plunger_lever_arm` (B, N) and `cdd_nn` (B, N−1): current
nearest-neighbour inter-dot capacitances.

## What the images look like

![Example CSDs](figures/csd_examples.png)

Regenerate with `python scripts/plot_csd_examples.py`. Values are absolute sensor units, about
[0, 1.3] (1st–99th percentile 0.01–1.29, measured over random states). About 7 % of scans are
nearly flat (empty or single-charge regions), so encoders should use a **fixed** affine
normalization, not per-image standardization, which would blow up noise in flat scans.

## Full-gate option: tunnel coupling and observability [ours]

`EnvConfig(tunnel_coupling=True)` (default False, so earlier runs are unchanged) adds two things
meant to make the barrier state visible:

* **Tunnel broadening.** For every pixel and adjacent pair j, the competing state that moves one
  charge between dots j and j+1 has detuning ε = F(alt) − F(q) (QArray's energy). With tunnel
  coupling t_j = 0.15 · exp(κ_j (v_Bj − v*_Bj)) the sensor sees the two-level mixture
  p = ½(1 − ε/√(ε² + 4t²)), i.e. inter-dot lines blur as the barrier opens. This mirrors the
  paper's "base tunnel coupling + exponential factor" parameters; the target t* is fixed.
* **Asymmetric sensor.** Each pair's sensor couples to the farther dot with a factor U(0, 0.3).
  With symmetric couplings an inter-dot charge transfer is almost invisible to the sensor, which
  hides exactly the features barriers control. Extra random draws happen only when enabled.

**Observability probe** (`scripts/probe_observability.py`): a CNN trained on 16 000 single
2-dot CSDs near target (plunger offsets ±3 V, barrier ±8 V), R² on 2 000 held-out devices:

| simulator | barrier offset | dot charge errors | plunger gate offsets |
|---|---|---|---|
| base (barrier changes inter-dot capacitance only) | 0.03 | 0.91 / 0.90 | 0.77 / 0.76 |
| + tunnel broadening, t* = 0.08…0.4, mild sensor asymmetry | 0.04–0.07 | 0.85–0.86 | 0.64–0.75 |
| + tunnel broadening t* = 0.15, strong asymmetry (adopted) | 0.18 | 0.79 / 0.79 | 0.50 / 0.51 |

Two conclusions. (1) Dot charge errors are far more readable than gate offsets, supporting the
device-state reward (docs/interface.md). (2) In our simulator a barrier's offset is barely
identifiable from a single pair CSD: its main effect is a cross-talk shift that looks like a
plunger move. This explains why full-gate learning is much weaker than plunger-only learning,
and is a limitation of our simulator relative to the paper's (whose barrier modelling is not
fully specified).

## Sanity floor

The constant policy that sets every gate to mid-range (`qadapt.evaluation.center_policy`),
100 evaluation devices, 48 px, measured after widening the target placement:

| setting | conv. % at 2 / 5 / 10 % | final score |
|---|---|---|
| 2 dots, plungers only | 0 / 2 / 10 | 0.912 |
| 2 dots, with barriers | 0 / 0 / 5 | 0.867 |
| 4 dots, plungers only | 0 / 0 / 0 | 0.920 |
| 4 dots, with barriers | 0 / 0 / 0 | 0.859 |

The paper's Fig. 3 score is a mean normalized distance, so even this policy scores 0.86–0.92.
Scores must be read against this floor; convergence rates at 2 % and 5 % are the informative metrics.

## Throughput

One `step()` acquires N−1 CSDs per env. Measured on a 24-core CPU (QArray's Rust solver is
multi-threaded), 48 px, random voltages: 2 dots ≈ 660, 4 dots ≈ 240, 8 dots ≈ 33 env-steps/s.
The solver takes about two thirds of the time. Smaller images are roughly proportionally faster.
