# QADAPT reproduction: multi-agent RL for quantum-dot array tuning

An independent, scaled-down reimplementation of
*Action-Factored Multi-Agent Reinforcement Learning for Scalable Quantum Device Tuning*
(De Nicolo, Marchand et al., arXiv:2607.09422), built on the [QArray](https://github.com/b-vanstraaten/qarray) simulator.

> Status: complete for the trimmed scope (2026-12-03). Results: [docs/results.md](docs/results.md).
> Interface [docs/interface.md](docs/interface.md), simulator [docs/simulator.md](docs/simulator.md),
> virtualization [docs/virtualization.md](docs/virtualization.md), trainer [docs/trainer.md](docs/trainer.md),
> off-policy baselines [docs/offpolicy.md](docs/offpolicy.md), Dreamer-style baseline [docs/dreamer.md](docs/dreamer.md),
> what the paper leaves unspecified [docs/paper_gaps.md](docs/paper_gaps.md).

## Layout

```
docs/          paper notes and the environment interface contract
src/qadapt/    env/, virtualization/, rl/ (PPO variants), offpolicy/ (MADDPG, FACMAC), dreamer/, baselines/
scripts/       train*.py, evaluate.py, run_queue.py (frozen serial queues), aggregate_results.py, probes
tests/         pytest suite
experiments/   run configs + metric summaries (heavy artifacts git-ignored)
```

## Setup

Requires Python 3.12 (`qarray-rust-core` ships no wheels for 3.13).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[sim,dev]"
# then install the PyTorch build for your hardware (see requirements.txt)
python -m pytest
```

## Running

```bash
# Example CSDs from the simulator -> docs/figures/csd_examples.png
python scripts/plot_csd_examples.py

# Train shared-parameter PPO (IPPO, no virtualization) on 2 dots, plungers only
python scripts/train.py --env qarray --n-dots 2 --no-barriers --iterations 200 --run-id ippo-n2

# Virtualization: train f_virt, validate the Kalman estimator, then train QADAPT
python scripts/train_fvirt.py --img-size 32 --out experiments/fvirt-h32-s0
python scripts/eval_virtualization.py experiments/fvirt-h32-s0/fvirt.pt --n-dots 4
python scripts/train.py --env qarray --n-dots 4 --img-size 32 --virt kalman \
    --fvirt experiments/fvirt-h32-s0/fvirt.pt --run-id qadapt-n4

# Evaluate a checkpoint (paper Table 1 protocol), zero-shot on other array sizes
python scripts/evaluate.py experiments/ippo-n2/best.pt --n-dots 2 3 4 --trials 100

# Sanity floor: every gate at mid-range, ignoring all measurements
python scripts/evaluate.py center --n-dots 2 4 --trials 100 --out experiments/center-floor

# Classical baselines (reward-oracle access), see docs/trainer.md
python -m qadapt.baselines.benchmark --kind qarray --dots 2 4 --output experiments/baselines-dev
```

Evaluation devices are seeded with `qadapt.evaluation.eval_seeds`, disjoint from training seeds,
so RL policies, the centre floor and classical baselines can be compared on identical devices.

## Scope

What is reproduced faithfully, what is simplified, and what was guessed is tracked in
[docs/paper_gaps.md](docs/paper_gaps.md) and will be summarised with the results.
