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
scripts/       entry points (CSD figure; training / evaluation to come)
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

## Scope

What is reproduced faithfully, what is simplified, and what was guessed is tracked in
[docs/paper_gaps.md](docs/paper_gaps.md) and will be summarised with the results.
