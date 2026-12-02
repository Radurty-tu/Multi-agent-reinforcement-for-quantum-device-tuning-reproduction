# QADAPT reproduction: multi-agent RL for quantum-dot array tuning

An independent, scaled-down reimplementation of
*Action-Factored Multi-Agent Reinforcement Learning for Scalable Quantum Device Tuning*
(De Nicolo, Marchand et al., arXiv:2607.09422), built on the [QArray](https://github.com/b-vanstraaten/qarray) simulator.

> Status: stage 1 done. Interface ([docs/interface.md](docs/interface.md)), a stub env, and the
> QArray physics env ([docs/simulator.md](docs/simulator.md)). Training and baselines in progress;
> no results yet.

## Layout

```
docs/          paper notes and the environment interface contract
src/qadapt/    env/ (interface, rewards, stub, QArray env), rl/, baselines/
scripts/       entry points: train.py, evaluate.py, plot_csd_examples.py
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
