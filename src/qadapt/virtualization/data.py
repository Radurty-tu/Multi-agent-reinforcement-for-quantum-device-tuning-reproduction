"""Supervised data for f_virt: pair CSDs labelled with the simulator's true cross-talk.

For pair CSD k (rows sweep P_k, columns sweep P_{k+1}) the labels are the four couplings whose
effect can appear in that scan (simulator units, i.e. relative to each dot's own lever arm):

    0: ct[k,   k+1]  P_{k+1} -> dot k        (nearest)
    1: ct[k+1, k  ]  P_k     -> dot k+1      (nearest)
    2: ct[k+2, k  ]  P_k     -> dot k+2      (second nearest; masked if k+2 >= N)
    3: ct[k-1, k+1]  P_{k+1} -> dot k-1      (second nearest; masked if k-1 < 0)

Second-nearest couplings are only visible through faint transition lines of the outer dots,
so they are expected to be estimated poorly (the paper reports the same, Fig. 2b).
"""

from __future__ import annotations

import numpy as np

from ..env.device import render_csds, sample_device

N_LABELS = 4
LABEL_NAMES = ("nn_right_on_left", "nn_left_on_right", "nnn_left_on_k+2", "nnn_right_on_k-1")


def pair_labels(crosstalk: np.ndarray, k: int):
    """(labels, mask) for pair k of an N-dot crosstalk matrix."""
    n = crosstalk.shape[0]
    y = np.zeros(N_LABELS, np.float32)
    m = np.zeros(N_LABELS, bool)
    y[0], y[1], m[:2] = crosstalk[k, k + 1], crosstalk[k + 1, k], True
    if k + 2 < n:
        y[2], m[2] = crosstalk[k + 2, k], True
    if k - 1 >= 0:
        y[3], m[3] = crosstalk[k - 1, k + 1], True
    return y, m


def _offsets(rng: np.random.Generator, n: int) -> np.ndarray:
    """Plunger offsets from target (sim volts): mostly near target, some far (pure-noise scans)."""
    u = rng.random()
    width = 3.0 if u < 0.5 else 15.0 if u < 0.8 else 60.0
    return rng.uniform(-width, width, n)


def generate(n_devices: int, configs_per_device: int = 4, n_dots: int = 4, img_size: int = 48,
             seed: int = 0, tunnel_coupling: bool = False):
    """Returns dict with X (M,1,H,W) float32 raw CSDs, Y (M,4), mask (M,4), pair_dist (M,) sim volts."""
    rng = np.random.default_rng(seed)
    X, Y, M, D = [], [], [], []
    for _ in range(n_devices):
        dev = sample_device(n_dots, rng, sensor_asymmetry=tunnel_coupling)
        ct = dev.crosstalk()
        for _ in range(configs_per_device):
            vp = dev.vp_target + _offsets(rng, n_dots)
            vb = dev.vb_target + rng.uniform(-8.0, 8.0, n_dots - 1)
            csd = render_csds(dev, dev.model(vb), vp, vb, img_size, rng, tunnel_coupling=tunnel_coupling)
            dist = np.abs(vp - dev.vp_target)
            for k in range(n_dots - 1):
                y, m = pair_labels(ct, k)
                X.append(csd[k])
                Y.append(y)
                M.append(m)
                D.append(max(dist[k], dist[k + 1]))
    return {"X": np.stack(X)[:, None].astype(np.float32), "Y": np.stack(Y), "mask": np.stack(M),
            "pair_dist": np.asarray(D, np.float32)}
