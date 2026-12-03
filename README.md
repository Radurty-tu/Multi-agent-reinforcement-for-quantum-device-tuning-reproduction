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

The commands below are the exact settings used for the reported runs: 4 dots, 32 px CSDs,
device-state (`--reward-mode dot`) reward, 64k environment steps, validation seed 7, test seed 23.
Replace `--seed 0` / `-s0` with 1 and 2 for the other training seeds.

```bash
# Example CSDs from the simulator -> docs/figures/csd_examples.png
python scripts/plot_csd_examples.py

# Shared settings for every learner (setting P: plungers only)
COMMON="--env qarray --n-dots 4 --num-envs 16 --img-size 32 --max-steps 50 --eval-trials 32 \
        --validation-seed 7 --reward-mode dot --no-barriers --out experiments"
PPO="--rollout-steps 8 --minibatch-size 128 --update-epochs 4 --lr 0.001 --iterations 500 --eval-every 50"

# Cross-talk estimator f_virt (add --tunnel-coupling and another --out for setting F)
python scripts/train_fvirt.py --img-size 32 --seed 0 --out experiments/fvirt-h32-s0
python scripts/eval_virtualization.py experiments/fvirt-h32-s0/fvirt.pt --n-dots 4

# IPPO, QADAPT, w/o Kalman, oracle, single-agent, MAPPO, QADAPT with gamma = 0.9
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5d-ippo-n4-s0   --virt none
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5d-qadapt-n4-s0 --virt kalman --fvirt experiments/fvirt-h32-s0/fvirt.pt
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5d-cnn-n4-s0    --virt cnn    --fvirt experiments/fvirt-h32-s0/fvirt.pt
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5d-oracle-n4-s0 --virt oracle
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5d-single-n4-s0 --mode single
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5e-mappo-n4-s0  --critic centralized
python scripts/train.py $COMMON $PPO --seed 0 --run-id s5e-gamma09-n4-s0 --gamma 0.9 \
    --virt kalman --fvirt experiments/fvirt-h32-s0/fvirt.pt          # QADAPT with gamma = 0.9

# Off-policy baselines and the compact Dreamer-style agent (64k env steps)
python scripts/train_offpolicy.py $COMMON --algo maddpg --env-steps 64000 --eval-every 6400 --seed 0 --run-id s5d-maddpg-n4-s0
python scripts/train_offpolicy.py $COMMON --algo facmac --env-steps 64000 --eval-every 6400 --seed 0 --run-id s5d-facmac-n4-s0
python scripts/train_dreamer.py   $COMMON --env-steps 64000 --eval-every 6400 --seed 0 --run-id s5d-dreamerv2-n4-s0

# Test: 100 held-out devices, 100 cycles, for best.pt and last.pt; extra --n-dots values = zero-shot
python scripts/evaluate.py experiments/s5d-qadapt-n4-s0/best.pt --env qarray --n-dots 4 \
    --trials 100 --max-steps 100 --img-size 32 --seed 23
python scripts/evaluate.py experiments/s5d-qadapt-n4-s0/best.pt --env qarray --n-dots 2 3 4 6 8 \
    --trials 100 --max-steps 100 --img-size 32 --seed 23   # one validation-selected seed only

# Sanity floor: every gate at mid-range, ignoring all measurements
python scripts/evaluate.py center --n-dots 2 3 4 6 8 --no-barriers --reward-mode dot --trials 100 \
    --seed 23 --img-size 32 --out experiments/center-floor

# Classical baselines (reward-oracle access) on the same test devices
python -m qadapt.baselines.benchmark --kind qarray --dots 4 --eval-protocol --eval-trials 100 \
    --eval-seed 23 --budget 100 --img-size 32 --reward-mode dot --output experiments/s5c-baselines-n4

# Tables, per-seed JSON summaries and figures
python scripts/aggregate_results.py --prefix s5d --ckpt best --floor experiments/center-floor/eval_center.jsonl \
    --out docs/results_s5d.md
```

**Setting F (full gates):** drop `--no-barriers`, add `--tunnel-coupling` to training and to the floor, and use the
setting-F estimator. The selection of the zero-shot seed is done with
`scripts/select_checkpoint.py` on validation data only.

Evaluation devices are seeded with `qadapt.evaluation.eval_seeds`, disjoint from training seeds,
so RL policies, the centre floor and classical baselines can be compared on identical devices.

## Scope

This is a scaled-down, independent reproduction of the paper's quantum-dot experiments, written
from the paper text. It is not a full replication: the compute budget is orders of magnitude
smaller, and the barrier physics and several hyperparameters are our own choices. Results, including
what reproduced, what did not, and what was not run, are in [docs/results.md](docs/results.md).
The superconducting-qubit appendix is out of scope. What is faithful, simplified or guessed is
tracked in [docs/paper_gaps.md](docs/paper_gaps.md).
