# QADAPT reproduction: multi-agent RL for quantum-dot array tuning

An independent, scaled-down reimplementation of
*Action-Factored Multi-Agent Reinforcement Learning for Scalable Quantum Device Tuning*
(De Nicolo, Marchand et al., arXiv:2607.09422), built on the [QArray](https://github.com/b-vanstraaten/qarray) simulator.

> Status: stage 0 done. The environment interface and a stub environment exist
> ([docs/interface.md](docs/interface.md)). No physics simulator, training code or results yet.

## Layout

```
docs/          paper notes and the environment interface contract
src/qadapt/    env/ (interface, rewards, stub; QArray env to come), agents, virtualization
scripts/       entry points for training / evaluation (to come)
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
