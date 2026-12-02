# QADAPT reproduction: multi-agent RL for quantum-dot array tuning

An independent, scaled-down reimplementation of
*Action-Factored Multi-Agent Reinforcement Learning for Scalable Quantum Device Tuning*
(De Nicolo, Marchand et al., arXiv:2607.09422), built on the [QArray](https://github.com/b-vanstraaten/qarray) simulator.

> Status: setup only. No environment, training code or results yet.

## Layout

```
docs/          paper notes (what is specified vs. what we had to choose)
src/qadapt/    environment, agents, virtualization (to come)
scripts/       entry points for training / evaluation (to come)
experiments/   run configs + metric summaries (heavy artifacts git-ignored)
```

## Setup

Requires Python 3.12 (`qarray-rust-core` ships no wheels for 3.13).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# then install the PyTorch build for your hardware (see requirements.txt)
```

## Scope

What is reproduced faithfully, what is simplified, and what was guessed is tracked in
[docs/paper_gaps.md](docs/paper_gaps.md) and will be summarised with the results.
