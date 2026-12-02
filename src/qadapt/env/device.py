"""Device sampling and CSD rendering for the QArray environment. See docs/simulator.md.

Conventions: plunger voltages are handled in *simulator volts* (one unit = one transition spacing
of the dot under that plunger); QArray receives v_qarray = scale * v_sim. Barrier voltages are used
unscaled. Gate order everywhere: [P0..P(N-1), B0..B(N-2)].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from qarray import DotArray
except ImportError:  # pragma: no cover - only the stub env works without the "sim" extra
    DotArray = None

CDD_TARGET = 0.12           # nearest-neighbour inter-dot capacitance at the barrier target [ours]
CDD_CLIP = (0.01, 0.40)
SENSOR_OCCUPANCY = 0.53     # paper Table 2
MAX_WHITE_NOISE = 0.05      # paper Table 3
SENSOR_DECAY = 0.3          # sensor coupling decay per dot beyond the scanned pair [ours]
TUNNEL_TARGET = 0.15        # inter-dot tunnel coupling at the barrier target, energy units [ours]
TUNNEL_CLIP = (0.002, 1.0)


@dataclass
class Device:
    n: int
    cgd: np.ndarray          # (N, 2N-1) gate->dot capacitances
    cdd2: np.ndarray         # (N, N) second-neighbour inter-dot capacitances (symmetric)
    kappa: np.ndarray        # (N-1,) barrier exponential factor
    vb_target: np.ndarray    # (N-1,) barrier voltage giving CDD_TARGET
    cds: np.ndarray          # (N-1, N) sensor couplings, one sensor per scanned pair
    peak_width: float
    tel_p: float
    tel_amp: float
    p_lead: float
    p_inter: float
    scan: float              # CSD side length, simulator volts
    r0: float
    d_max: float
    d_total: float
    scale: np.ndarray = None      # (N,) qarray volts per simulator volt, per plunger
    vp_target: np.ndarray = None  # (N,) plunger target, simulator volts

    # -------------------------------------------------------------- physics
    def cdd(self, vb: np.ndarray) -> np.ndarray:
        """Non-Maxwell inter-dot capacitance matrix for barrier voltages vb."""
        nn = np.clip(CDD_TARGET * np.exp(self.kappa * (vb - self.vb_target)), *CDD_CLIP)
        c = self.cdd2.copy()
        i = np.arange(self.n - 1)
        c[i, i + 1] = c[i + 1, i] = nn
        return c

    def tunnel(self, vb: np.ndarray) -> np.ndarray:
        """(N-1,) inter-dot tunnel couplings; exponential in barrier voltage like the paper's
        'base tunnel coupling + exponential factor', with a fixed target value [ours]."""
        return np.clip(TUNNEL_TARGET * np.exp(self.kappa * (vb - self.vb_target)), *TUNNEL_CLIP)

    def model(self, vb: np.ndarray):
        return DotArray(Cdd=self.cdd(vb), Cgd=self.cgd, algorithm="default", implementation="rust",
                        charge_carrier="e", T=0.0)

    def crosstalk(self) -> np.ndarray:
        """(N, N) plunger->dot coupling in simulator units (C_gd scaled by 1/lever arm); unit diagonal.
        QArray's open-regime energy is (n - C_gd v)^T C^-1 (n - C_gd v), so the centre of charge
        region n is C_gd v = n and this matrix is exactly what ideal virtual gates must invert."""
        return self.cgd[:, : self.n] * self.scale[None, :]


def sample_device(n: int, rng: np.random.Generator, sensor_asymmetry: bool = False) -> Device:
    """Random device per paper Table 2. ``sensor_asymmetry`` (used with tunnel coupling): each pair's
    sensor sits closer to one of its two dots, so inter-dot transitions are visible [ours]. The extra
    random draws happen only when enabled, so default device streams are unchanged."""
    G = 2 * n - 1
    cgd = np.zeros((n, G))
    for i in range(n):
        for j in range(n):
            k = abs(i - j)
            cgd[i, j] = (rng.uniform(0.95, 1.0) if k == 0 else rng.uniform(0.3, 0.7) if k == 1
                         else rng.uniform(0.01, 0.3) if k == 2 else rng.uniform(0.0, 0.01) if k == 3 else 0.0)
        for b in range(n - 1):  # barrier b sits between dots b and b+1
            k = min(abs(i - b), abs(i - b - 1))
            cgd[i, n + b] = (rng.uniform(0.04, 0.08) if k == 0 else rng.uniform(0.01, 0.03) if k == 1
                             else rng.uniform(0.005, 0.015) if k == 2 else 0.0)
    cdd2 = np.zeros((n, n))
    for i in range(n - 2):
        cdd2[i, i + 2] = cdd2[i + 2, i] = rng.uniform(0.0, 0.1)
    cds = np.zeros((n - 1, n))
    for k in range(n - 1):
        for j in range(n):
            dist = 0 if j in (k, k + 1) else min(abs(j - k), abs(j - k - 1))
            cds[k, j] = rng.uniform(0.035, 0.05) * SENSOR_DECAY**dist
    if sensor_asymmetry:
        for k in range(n - 1):
            far = k + rng.integers(2)                       # the pair dot farther from the sensor
            cds[k, far] *= rng.uniform(0.0, 0.3)
    dev = Device(
        n=n, cgd=cgd, cdd2=cdd2,
        kappa=rng.uniform(0.15, 0.30, n - 1), vb_target=np.zeros(n - 1),
        cds=cds, peak_width=rng.uniform(0.05, 0.4),
        tel_p=rng.uniform(0.0, 0.01), tel_amp=rng.uniform(0.0, 0.012),
        p_lead=rng.uniform(0.2, 1.0), p_inter=rng.uniform(0.2, 1.0),
        scan=rng.uniform(3.0, 4.0), r0=rng.uniform(20.0, 30.0),
        d_max=rng.uniform(5.0, 10.0), d_total=rng.uniform(30.0, 40.0),
    )
    # simulator-volt scale (1 / lever arm) and plunger target: centre of the (1,..,1) region,
    # i.e. C_gd v = 1 with barriers at their target (see Device.crosstalk)
    Cp, Cb = cgd[:, :n], cgd[:, n:]
    dev.scale = 1.0 / np.diag(Cp)
    vq = np.linalg.solve(Cp, np.ones(n) - Cb @ dev.vb_target)
    dev.vp_target = vq / dev.scale
    return dev


# ------------------------------------------------------------------ rendering

def _latch(n: np.ndarray, p_lead: float, p_inter: float, rng: np.random.Generator) -> np.ndarray:
    """n: (R, C, N) ground-state charges, columns are the fast axis. Delays transitions."""
    out = n.copy()
    R, C = n.shape[:2]
    for j in range(1, C):
        prev, new = out[:, j - 1], n[:, j]
        changed = np.any(new != prev, axis=-1)
        lead = new.sum(-1) != prev.sum(-1)
        accept = rng.random(R) < np.where(lead, p_lead, p_inter)
        keep = changed & ~accept
        out[keep, j] = prev[keep]
    return out


def _telegraph(shape, p: float, amp: float, rng: np.random.Generator) -> np.ndarray:
    if p <= 0 or amp <= 0:
        return np.zeros(shape)
    flips = rng.random(int(np.prod(shape))) < p
    state = (np.cumsum(flips) + rng.integers(2)) % 2
    return amp * state.reshape(shape)


def _interdot_mixing(dev: Device, v: np.ndarray, q: np.ndarray, vb: np.ndarray, cds: np.ndarray):
    """Tunnel-coupling broadening of inter-dot transitions (two-level anticrossing) [ours].

    For each adjacent pair j and each pixel, the competing state moves one charge between dots j
    and j+1. With detuning ε = F(alt) − F(q) ≥ 0 (QArray's energy F) and tunnel coupling t_j,
    the excited-state weight is p = ½(1 − ε/√(ε² + 4t²)); the sensor sees the weighted mixture.
    v: (L, H, H, G) gate voltages (QArray units), q: (L, H, H, N) charges, cds: (L, N).
    Returns the sensor-potential correction (L, H, H)."""
    n = dev.n
    cdd = dev.cdd(vb)
    ci = np.linalg.inv(np.diag(cdd.sum(1) + dev.cgd.sum(1)) - cdd)
    r = q - np.einsum("lhwg,ng->lhwn", v, dev.cgd)            # n - C_gd v
    cir = np.einsum("lhwn,nm->lhwm", r, ci)
    t = dev.tunnel(vb)
    dx = np.zeros(q.shape[:3])
    for j in range(n - 1):
        delta = np.zeros(n)
        delta[j], delta[j + 1] = 1.0, -1.0
        quad = delta @ ci @ delta
        lin = cir @ delta                                     # δᵀ C⁻¹ r
        eps_p, eps_m = quad + 2 * lin, quad - 2 * lin         # F(q ± δ) − F(q)
        ok_p = q[..., j + 1] >= 1                             # q + δ needs a charge on dot j+1
        ok_m = q[..., j] >= 1
        eps_p = np.where(ok_p, eps_p, np.inf)
        eps_m = np.where(ok_m, eps_m, np.inf)
        use_p = eps_p <= eps_m
        eps = np.clip(np.where(use_p, eps_p, eps_m), 0.0, None)
        with np.errstate(invalid="ignore"):
            p = np.where(np.isfinite(eps), 0.5 * (1.0 - eps / np.sqrt(eps**2 + 4 * t[j] ** 2)), 0.0)
        sens = cds[:, j] - cds[:, j + 1]                      # sensor change for q + δ
        dx += p * np.where(use_p, 1.0, -1.0) * sens[:, None, None]
    return dx


def render_csds(dev: Device, model, vp_sim: np.ndarray, vb: np.ndarray, img_size: int,
                rng: np.random.Generator, tunnel_coupling: bool = False) -> np.ndarray:
    """All N-1 pair CSDs for one device at plunger voltages vp_sim (sim volts) and barriers vb.
    ``tunnel_coupling`` adds barrier-controlled broadening of inter-dot lines (docs/simulator.md).
    Returns (N-1, H, H) float32."""
    n, H = dev.n, img_size
    dist = np.abs(vp_sim - dev.vp_target)
    pair_d = np.maximum(dist[:-1], dist[1:])                 # (N-1,) distance of each scanned pair
    contrast = np.clip(1.0 - (pair_d - dev.r0) / dev.d_total, 0.0, 1.0)
    sigma = MAX_WHITE_NOISE * np.clip((pair_d - dev.r0) / dev.d_max, 0.0, 1.0)
    out = np.zeros((n - 1, H, H), np.float32)
    live = np.flatnonzero(contrast > 0)                      # fully faded scans are pure noise: skip physics
    if len(live):
        g = np.linspace(-dev.scan / 2, dev.scan / 2, H)
        base = np.concatenate([vp_sim * dev.scale, vb])
        pts = np.empty((len(live), H * H + 1, 2 * n - 1))
        for row, k in enumerate(live):
            v = np.broadcast_to(base, (H, H, 2 * n - 1)).copy()
            v[..., k] += g[:, None] * dev.scale[k]
            v[..., k + 1] += g[None, :] * dev.scale[k + 1]
            pts[row, :-1] = v.reshape(-1, 2 * n - 1)
            pts[row, -1] = base                              # window centre (sensor reference)
        charges = model.ground_state_open(pts.reshape(-1, 2 * n - 1)).reshape(len(live), H * H + 1, n)
        q = _latch(charges[:, :-1].reshape(len(live) * H, H, n), dev.p_lead, dev.p_inter, rng)
        q = q.reshape(len(live), H, H, n)
        # sensor k couples to dots via cds[k]; potential relative to the window-centre charge state
        x = SENSOR_OCCUPANCY + np.einsum("lhwn,ln->lhw", q - charges[:, -1][:, None, None, :], dev.cds[live])
        if tunnel_coupling:
            v_live = pts[:, :-1].reshape(len(live), H, H, 2 * n - 1)
            x = x + _interdot_mixing(dev, v_live, q, vb, dev.cds[live])
        x = x + _telegraph(x.shape, dev.tel_p, dev.tel_amp, rng)
        m = np.arange(-2, 3)[:, None, None, None]
        signal = (1.0 / (1.0 + ((x[None] - m - 0.5) / dev.peak_width) ** 2)).sum(0)
        out[live] = contrast[live, None, None] * signal
    noisy = np.flatnonzero(sigma > 0)
    if len(noisy):
        out[noisy] += sigma[noisy, None, None] * rng.standard_normal((len(noisy), H, H))
    return out
