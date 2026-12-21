"""On-the-fly light-curve simulator: the training prior of the Neural Posterior Periodogram.

Every call to :func:`simulate` draws one multi-band light curve (up to three bands) from an
explicit mixture of survey cadences, noise models, periodic variable classes and aperiodic
"null" processes. Magnitudes throughout (larger = fainter).

The period label of each class is the catalogue convention: the orbital period for eclipsing
and ellipsoidal binaries, the formal (double-wave) period for RV Tauri stars, the rotation
period for spotted stars, the dominant mode for multi-periodic pulsators.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

#: Simulator version. 2 adds curvature cues (pulsators: pointed maxima / broad minima; contact
#: binaries: the physical Rucinski envelope, pointed minima / broad maxima), HADS as half of the
#: delta Scuti draws, detection-limit censoring + bright-end saturation, and lunar (27.3 d and
#: 29.5 d) systematics, alone and mixed into other light curves, and uncorrelated excess scatter
#: ("flicker") among the constant curves. Set
#: NPP_SIM_VERSION=2 (inherited by data-loader workers).
#: Version 3 adds: unequal ellipsoidal minima/maxima (gravity darkening, Doppler beaming) for
#: ELL/EB/EA; RV Tau labels that follow the visible alternation (formal double period only when
#: the alternating minima are visible, else the single period); more Gaia cadences and AGN-like
#: DRW nulls, drawn more often for sparse (Gaia, LSST) cadences.
#: Version 4 adds early Rubin campaigns, TESS artifacts and quadratic phase drift.
SIM_VERSION = int(os.environ.get("NPP_SIM_VERSION", "1"))

YEAR = 365.25
LUNAR = 29.530589
SIDEREAL_MONTH = 27.321662
SIDEREAL_DAY = 0.99726957

#: Variable classes (index = class id used by the class head).
CLASSES = [
    # periodic
    "RRAB", "RRC", "RRD", "CEP", "RVTAU", "DSCT", "GDOR", "MIRA", "SR", "ROT",
    "EW", "EA", "EB", "ELL", "GENERIC",
    # aperiodic
    "CONST", "DRW", "REDNOISE", "LOWQ", "YSO", "FLARE", "OUTBURST", "MICROLENS",
    "TREND", "SYSTEMATIC",
]
N_PERIODIC_CLASSES = 15
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

PERIODIC_WEIGHTS = {
    "RRAB": 9, "RRC": 6, "RRD": 1.5, "CEP": 7, "RVTAU": 1.5, "DSCT": 8, "GDOR": 3,
    "MIRA": 5, "SR": 6, "ROT": 13, "EW": 12, "EA": 13, "EB": 5, "ELL": 2.5, "GENERIC": 8,
}
APERIODIC_WEIGHTS = {
    "CONST": 24, "DRW": 18, "REDNOISE": 14, "LOWQ": 8, "YSO": 8, "FLARE": 6,
    "OUTBURST": 5, "MICROLENS": 4, "TREND": 7, "SYSTEMATIC": 6,
}
if SIM_VERSION >= 2:
    APERIODIC_WEIGHTS["SYSTEMATIC"] = 9

CADENCES = ["ZTF", "ASASSN", "GAIA", "LSST", "OGLE", "TESS", "RANDOM"]
CADENCE_WEIGHTS = [0.25, 0.15, 0.12, 0.13, 0.10, 0.10, 0.15]
if SIM_VERSION >= 3:  # more Gaia-like sparse cadences
    CADENCE_WEIGHTS = [0.22, 0.15, 0.18, 0.13, 0.10, 0.10, 0.12]
if SIM_VERSION >= 4:
    CADENCE_WEIGHTS = [0.18, 0.12, 0.16, 0.20, 0.09, 0.16, 0.09]

LSST_LAMBDA = {"u": 367.0, "g": 482.0, "r": 622.0, "i": 755.0, "z": 869.0, "y": 971.0}
MAX_POINTS_PER_BAND = 1500
MAX_POINTS_TOTAL = 2500


@dataclass
class LightCurveSim:
    """One simulated (or real) multi-band light curve, bands sorted by wavelength."""

    t: np.ndarray  # float64 days, all bands concatenated
    y: np.ndarray  # magnitudes
    dy: np.ndarray  # reported 1-sigma errors
    band: np.ndarray  # int slot 0..n_bands-1 (ascending wavelength)
    lam: np.ndarray  # (n_bands,) effective wavelength in nm
    periodic: bool = False
    f_true: float = float("nan")  # cycles/day, NaN if aperiodic
    cls: int = -1
    cadence: str = ""
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------

def _logu(rng, lo, hi, size=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))


def _circ_dist(a, b):
    d = np.abs(a - b) % 1.0
    return np.minimum(d, 1.0 - d)


def _subsample(rng, t, cap):
    if t.size > cap:
        t = np.sort(rng.choice(t, cap, replace=False))
    return t


def _rff_process(rng, t, tau, n_feat=24):
    """Smooth zero-mean, unit-variance random function of time (squared-exp GP via RFF)."""
    w = rng.normal(0.0, 1.0 / tau, n_feat)
    ph = rng.uniform(0, 2 * np.pi, n_feat)
    return np.sqrt(2.0 / n_feat) * np.cos(np.outer(t, w) + ph).sum(axis=1)


def _ar_grid_process(rng, t, dt, kind, **kw):
    """Simulate a stationary process on a regular grid and interpolate to ``t``."""
    t0, t1 = t.min() - dt, t.max() + dt
    n = int(np.ceil((t1 - t0) / dt)) + 3
    n_burn = 0
    if kind == "ou":
        tau = kw["tau"]
        a = np.exp(-dt / tau)
        n_burn = int(min(5 * tau / dt, 20000))
        e = rng.normal(0, np.sqrt(1 - a * a), n + n_burn)
        x = np.empty(n + n_burn)
        x[0] = rng.normal()
        for i in range(1, n + n_burn):  # short loops (n <~ 2e4)
            x[i] = a * x[i - 1] + e[i]
    elif kind == "sho":
        period, q = kw["period"], kw["q"]
        tau = q * period / np.pi
        r = np.exp(-dt / tau)
        th = 2 * np.pi * dt / period
        a1, a2 = 2 * r * np.cos(th), -r * r
        n_burn = int(min(5 * tau / dt, 20000))
        e = rng.normal(0, 1, n + n_burn)
        x = np.zeros(n + n_burn)
        for i in range(2, n + n_burn):
            x[i] = a1 * x[i - 1] + a2 * x[i - 2] + e[i]
    else:
        raise ValueError(kind)
    x = x[n_burn:]
    x = (x - x.mean()) / (x.std() + 1e-12)
    grid = t0 + dt * np.arange(n)
    return np.interp(t, grid, x)


def _powerlaw_noise(rng, t, alpha):
    t0, t1 = t.min(), t.max()
    n = 8192
    span = (t1 - t0) * 1.5 + 1.0
    freqs = np.fft.rfftfreq(n, d=span / n)
    amp = np.zeros_like(freqs)
    amp[1:] = freqs[1:] ** (-alpha / 2)
    spec = amp * (rng.normal(size=freqs.size) + 1j * rng.normal(size=freqs.size))
    x = np.fft.irfft(spec, n)
    x = (x - x.mean()) / (x.std() + 1e-12)
    grid = t0 - 0.25 * (span - (t1 - t0)) + np.arange(n) * span / n
    return np.interp(t, grid, x)


def _fourier_eval(coef, phase):
    """Re sum_k c_k exp(2 pi i k phase), k = 1..H."""
    k = np.arange(1, coef.size + 1)
    return (np.exp(2j * np.pi * np.outer(phase, k)) @ coef).real


def _coef_from_samples(s, h):
    n = s.size
    c = np.fft.rfft(s)[1 : h + 1] * 2.0 / n
    return c  # Re sum_k c_k e^{2 pi i k phi} reproduces s (minus its mean)


def _normalize_ptp(coef, n=512):
    ph = np.arange(n) / n
    v = _fourier_eval(coef, ph)
    ptp = v.max() - v.min()
    return coef / max(ptp, 1e-12)


def _planck_ratio(lam_nm, t2, t1):
    """Surface-brightness ratio B_lambda(T2)/B_lambda(T1)."""
    c2 = 1.438777e7  # nm K
    x1 = c2 / (lam_nm * t1)
    x2 = c2 / (lam_nm * t2)
    return np.expm1(x1) / np.expm1(x2)


# --------------------------------------------------------------------------------------
# cadences: each returns (list_of_time_arrays, list_of_lambdas)
# --------------------------------------------------------------------------------------

def _nights(rng, t_span, season_len, p_night, sites=(0.0,)):
    days = np.arange(int(np.ceil(t_span)) + 1, dtype=float)
    ph = rng.uniform(0, YEAR)
    seasonal = season_len < YEAR - 1
    if seasonal:
        pos = (days + ph) % YEAR
        days = days[pos < season_len]
    days = days[rng.random(days.size) < p_night]
    if days.size == 0:
        return days
    s = (((days + ph) % YEAR) / season_len - 0.5) if seasonal else np.zeros(days.size)
    site = np.asarray(sites)[rng.integers(0, len(sites), days.size)]
    return days + 0.5 + site + 0.22 * s + rng.normal(0, 0.035, days.size)


def _visits(rng, nights, p_band, max_rep, spacing=(0.015, 0.06)):
    sel = nights[rng.random(nights.size) < p_band]
    if sel.size == 0:
        return sel
    reps = rng.integers(1, max_rep + 1, sel.size)
    t = np.repeat(sel, reps)
    k = np.concatenate([np.arange(r) for r in reps])
    return np.sort(t + k * rng.uniform(*spacing) + rng.normal(0, 0.004, t.size))


def cad_ztf(rng):
    t_span = _logu(rng, 250, 2300)
    season = YEAR if rng.random() < 0.15 else rng.uniform(140, 300)
    nights = _nights(rng, t_span, season, _logu(rng, 0.12, 0.9))
    ts, lams = [], []
    for lam, p, rep in ((472.0, rng.uniform(0.4, 0.95), 2), (633.0, rng.uniform(0.5, 1.0), 2)):
        ts.append(_visits(rng, nights, p, rep))
        lams.append(lam)
    if rng.random() < 0.5:
        ts.append(_visits(rng, nights, rng.uniform(0.04, 0.3), 1))
        lams.append(782.0)
    return ts, lams


def cad_asassn(rng):
    t_span = rng.uniform(1000, 3700)
    season = rng.uniform(180, 300)
    sites = tuple(rng.uniform(-0.45, 0.45, rng.integers(1, 5)))
    nights = _nights(rng, t_span, season, rng.uniform(0.15, 0.75), sites)
    t_all = _visits(rng, nights, 1.0, 1)
    mode = rng.random()
    if mode < 0.35:  # g only
        return [t_all], [480.0]
    t_switch = rng.uniform(0.25, 0.75) * t_span
    overlap = rng.uniform(0, 200)
    tv = t_all[t_all < t_switch + overlap]
    tg = t_all[t_all > t_switch - overlap]
    if mode < 0.5:
        return [tv], [551.0]
    return [tg, tv], [480.0, 551.0]


def cad_gaia(rng):
    t_span = rng.uniform(500, 1100)
    n_groups = rng.integers(8, 40)
    groups = np.sort(rng.uniform(0, t_span, n_groups))
    t = []
    for g in groups:
        n_tr = rng.integers(1, 4)
        for j in range(n_tr):
            base = g + j * 0.25 + rng.normal(0, 0.01)
            t.append(base)
            if rng.random() < 0.7:
                t.append(base + 106.5 / 1440.0)
    t = np.sort(np.array(t))
    ts, lams = [], []
    for lam in (510.0, 621.0, 777.0):
        keep = rng.random(t.size) > (0.0 if lam == 621.0 else rng.uniform(0.0, 0.15))
        ts.append(t[keep])
        lams.append(lam)
    return ts, lams


def cad_lsst(rng):
    if SIM_VERSION >= 4 and rng.random() < 0.7:
        # Forced photometry in dense runs, optionally followed by sparse alerts.
        nights = np.sort(rng.choice(13, rng.integers(3, 11), replace=False))
        tail = rng.random() < 0.75
        bands = rng.choice(list(LSST_LAMBDA), rng.integers(2, 4), replace=False)
        ts = []
        for _ in bands:
            groups = [nt + rng.uniform(0, 0.2) + np.arange(rng.integers(4, 45))
                      * rng.uniform(30, 120) / 86400 for nt in nights]
            if tail:
                count = rng.integers(6, 35)
                groups.append(rng.choice(np.arange(18, 200), count, replace=False)
                              + rng.uniform(0, 0.2, count))
            ts.append(np.sort(np.concatenate(groups)))
        return ts, [LSST_LAMBDA[b] for b in bands]
    t_span = _logu(rng, 150, 3650)
    season = rng.uniform(150, 240)
    nights = _nights(rng, t_span, season, _logu(rng, 0.04, 0.35))
    names = list(LSST_LAMBDA)
    w = np.array([0.07, 0.10, 0.22, 0.22, 0.20, 0.19])
    n_b = rng.integers(1, 4)
    chosen = rng.choice(names, n_b, replace=False, p=w)
    ts = {b: [] for b in chosen}
    for nt in nights:
        for k in range(2):
            b = names[rng.choice(6, p=w)]
            if b in ts:
                ts[b].append(nt + k * rng.uniform(0.01, 0.04))
    return [np.array(sorted(ts[b])) for b in chosen], [LSST_LAMBDA[b] for b in chosen]


def cad_ogle(rng):
    t_span = rng.uniform(600, 3000)
    nights = _nights(rng, t_span, rng.uniform(200, 260), rng.uniform(0.2, 0.9))
    t_i = _visits(rng, nights, 1.0, int(rng.integers(1, 4)), spacing=(0.02, 0.15))
    nv = int(rng.integers(8, 120))
    t_v = np.sort(rng.choice(t_i, min(nv, t_i.size), replace=False)) + 0.01 if t_i.size else t_i
    if rng.random() < 0.2:
        return [t_i], [806.0]
    return [t_v, t_i], [551.0, 806.0]


def cad_tess(rng):
    n_sec = rng.integers(1, 4)
    contiguous = rng.random() < 0.6
    dt = 1.0 / 24.0 if rng.random() < 0.5 else 0.5 / 24.0
    t = []
    start = 0.0
    for _ in range(n_sec):
        grid = np.arange(0.0, 27.4, dt)
        gap = (grid > 13.0) & (grid < 14.0)
        t.append(start + grid[~gap])
        start += 27.4 if contiguous else rng.uniform(300, 750)
    t = np.concatenate(t)
    t = t[rng.random(t.size) > rng.uniform(0, 0.1)]
    return [t], [800.0]


def cad_random(rng):
    t_span = _logu(rng, 15, 3000)
    n_b = rng.integers(1, 4)
    lams = sorted(rng.choice([367.0, 445.0, 480.0, 551.0, 622.0, 658.0, 755.0, 806.0, 869.0],
                             n_b, replace=False))
    ts = []
    for _ in range(n_b):
        n = int(_logu(rng, 12, 600))
        if rng.random() < 0.5:
            t = rng.uniform(0, t_span, n)
        else:  # clumped
            nc = max(1, int(rng.integers(2, 30)))
            centres = rng.uniform(0, t_span, nc)
            t = centres[rng.integers(0, nc, n)] + rng.normal(0, rng.uniform(0.05, 5), n)
        ts.append(np.sort(t))
    return ts, list(lams)


CADENCE_FUNCS = {
    "ZTF": cad_ztf, "ASASSN": cad_asassn, "GAIA": cad_gaia, "LSST": cad_lsst,
    "OGLE": cad_ogle, "TESS": cad_tess, "RANDOM": cad_random,
}


# --------------------------------------------------------------------------------------
# periodic signal models: each returns (period, fn(t_list, lam_list) -> list of mag arrays)
# --------------------------------------------------------------------------------------

def _chromatic(lam, beta, ref=551.0):
    return (np.asarray(lam) / ref) ** (-beta)


def _pulsator_coef(rng, rise, h=14, bump=0.0, bump_phase=0.75, bump_w=0.05, sharp=1.0):
    n = 512
    ph = np.arange(n) / n
    w = np.where(ph < rise, 0.5 * ph / rise, 0.5 + 0.5 * (ph - rise) / (1 - rise))
    s = -np.cos(2 * np.pi * w)
    if sharp != 1.0:
        s = np.sign(s) * np.abs(s) ** sharp
    if SIM_VERSION >= 2:  # pointed maxima, broad minima
        kap = rng.uniform(0.0, 1.5)
        if kap > 1e-3:
            s = np.expm1(kap * s) / kap
    if bump:
        s = s + bump * np.exp(-0.5 * (_circ_dist(ph, bump_phase) / bump_w) ** 2)
    return _normalize_ptp(_coef_from_samples(s, h))


def _periodic_from_coef(rng, coef, period, amp, beta, phase_lag=0.02, jitter=None, ampmod=None):
    """Generic periodic model: brightness shape ``coef`` (ptp 1), mag amplitude ``amp`` at 551 nm."""
    t0 = rng.uniform(0, period)
    lags = rng.normal(0, phase_lag, 3)
    # small per-band shape changes
    tilt = rng.normal(0, 0.05, 3)

    def fn(ts, lams):
        out = []
        for j, (t, lam) in enumerate(zip(ts, lams)):
            ph = (t - t0) / period + lags[j] * (lam - 551.0) / 250.0
            if jitter is not None:
                ph = ph + jitter(t)
            c = coef.copy()
            if c.size > 1:
                c[1:] = c[1:] * (1 + tilt[j] * (551.0 - lam) / 250.0)
            a = amp * _chromatic(lam, beta)
            if ampmod is not None:
                a = a * ampmod(t)
            out.append(-a * _fourier_eval(c, ph % 1.0))
        return out

    return fn


def sig_rrab(rng):
    period = float(np.clip(rng.normal(0.57, 0.09), 0.33, 1.0))
    amp = rng.uniform(0.35, 1.3)
    coef = _pulsator_coef(rng, rng.uniform(0.10, 0.22), bump=rng.uniform(0, 0.15),
                          bump_phase=rng.uniform(0.6, 0.9), bump_w=rng.uniform(0.02, 0.06),
                          sharp=rng.uniform(0.8, 1.2))
    jitter = ampmod = None
    if rng.random() < 0.3:  # Blazhko
        pb, psi, psi2 = _logu(rng, 15, 300), rng.uniform(0, 6.3), rng.uniform(0, 6.3)
        am, pm = rng.uniform(0.05, 0.4), rng.uniform(0.0, 0.05)

        def ampmod(t, pb=pb, psi=psi, am=am):
            return 1 + am * np.sin(2 * np.pi * t / pb + psi)

        def jitter(t, pb=pb, psi2=psi2, pm=pm):
            return pm * np.sin(2 * np.pi * t / pb + psi2)

    return period, _periodic_from_coef(rng, coef, period, amp, rng.uniform(0.8, 1.5),
                                       jitter=jitter, ampmod=ampmod)


def sig_rrc(rng):
    period = rng.uniform(0.2, 0.45)
    coef = _pulsator_coef(rng, rng.uniform(0.35, 0.5), sharp=rng.uniform(0.8, 1.1))
    return period, _periodic_from_coef(rng, coef, period, rng.uniform(0.15, 0.6),
                                       rng.uniform(0.8, 1.4))


def sig_rrd(rng):
    p0 = rng.uniform(0.42, 0.58)
    p1 = p0 * rng.uniform(0.742, 0.748)
    a1 = rng.uniform(0.15, 0.4)
    a0 = a1 * rng.uniform(0.2, 1.4)
    dom = p1 if a1 >= a0 else p0
    fa = _periodic_from_coef(rng, _pulsator_coef(rng, 0.42), p1, a1, 1.1)
    fb = _periodic_from_coef(rng, _pulsator_coef(rng, 0.2), p0, a0, 1.1)
    def both(ts, lams):
        return [x + y for x, y in zip(fa(ts, lams), fb(ts, lams))]
    both.secondary = (1 / (p0 if dom == p1 else p1),)
    return dom, both


def sig_cep(rng):
    kind = rng.random()
    if kind < 0.6:  # fundamental classical / type II
        period = _logu(rng, 1.0, 80.0)
        coef = _pulsator_coef(rng, rng.uniform(0.18, 0.42), bump=rng.uniform(0, 0.25),
                              bump_phase=rng.uniform(0.1, 0.9), bump_w=rng.uniform(0.03, 0.08))
        amp = rng.uniform(0.2, 1.2)
    else:  # overtone / low amplitude
        period = _logu(rng, 0.25, 7.0)
        coef = _pulsator_coef(rng, rng.uniform(0.33, 0.5))
        amp = rng.uniform(0.05, 0.5)
    return period, _periodic_from_coef(rng, coef, period, amp, rng.uniform(0.9, 1.6))


def sig_rvtau(rng):
    period = _logu(rng, 20.0, 150.0)  # formal (double) period
    n = 512
    ph = np.arange(n) / n
    base = -np.cos(4 * np.pi * ph)
    deep = rng.uniform(0.0, 0.8) if SIM_VERSION >= 3 else rng.uniform(0.2, 0.8)
    s = base - deep * np.exp(-0.5 * (_circ_dist(ph, 0.0) / 0.08) ** 2)
    coef = _normalize_ptp(_coef_from_samples(s, 10))
    jit_tau = period * rng.uniform(3, 15)
    seed = rng.integers(1 << 31)

    def jitter(t, seed=seed, jit_tau=jit_tau):
        return 0.03 * _rff_process(np.random.default_rng(seed), t, jit_tau)

    fn = _periodic_from_coef(rng, coef, period, rng.uniform(0.3, 2.0), rng.uniform(1.0, 2.0),
                             jitter=jitter)
    if SIM_VERSION >= 3 and deep < 0.15:
        # alternation too weak to see: the catalogue (OGLE) period is the single cycle
        return period / 2.0, fn
    return period, fn


def _multimode(rng, freqs, amps, beta, shapes=None):
    parts = []
    for i, (f, a) in enumerate(zip(freqs, amps)):
        coef = shapes[i] if shapes is not None else np.array([1.0 + 0j]) * 0.5
        parts.append(_periodic_from_coef(rng, coef, 1.0 / f, a, beta, phase_lag=0.005))
    def combined(ts, lams):
        return [sum(p) for p in zip(*[fn(ts, lams) for fn in parts])]
    combined.secondary = tuple(freqs[1:])
    return combined


def sig_dsct(rng):
    if rng.random() < (0.5 if SIM_VERSION >= 2 else 0.35):  # HADS / SX Phe: large amplitude, asymmetric, mono-periodic
        period = _logu(rng, 0.03, 0.25)
        coef = _pulsator_coef(rng, rng.uniform(0.25, 0.45))
        return period, _periodic_from_coef(rng, coef, period, rng.uniform(0.15, 0.8),
                                           rng.uniform(0.8, 1.3))
    n_modes = int(rng.integers(1, 6))
    freqs = _logu(rng, 4.0, 50.0, n_modes)
    amps = _logu(rng, 0.004, 0.12, n_modes)
    amps[0] = amps.max() * rng.uniform(1.0, 2.5)
    return 1.0 / freqs[0], _multimode(rng, freqs, amps, rng.uniform(0.6, 1.2))


def sig_gdor(rng):
    n_modes = int(rng.integers(2, 6))
    f0 = _logu(rng, 0.3, 3.0)
    freqs = f0 * (1 + rng.uniform(-0.25, 0.25, n_modes))
    freqs[0] = f0
    amps = _logu(rng, 0.005, 0.08, n_modes)
    amps[0] = amps.max() * rng.uniform(1.1, 2.0)
    return 1.0 / f0, _multimode(rng, freqs, amps, rng.uniform(0.6, 1.3))


def sig_mira(rng):
    period = _logu(rng, 90.0, 650.0)
    coef = _pulsator_coef(rng, rng.uniform(0.32, 0.48), h=6)
    amp = rng.uniform(1.5, 6.5)
    seed_a, seed_p = rng.integers(1 << 31), rng.integers(1 << 31)
    a_j, p_j = rng.uniform(0.03, 0.2), rng.uniform(0.01, 0.06)

    def ampmod(t):
        return 1 + a_j * _rff_process(np.random.default_rng(seed_a), t, period * 0.7)

    def jitter(t):
        return p_j * _rff_process(np.random.default_rng(seed_p), t, period * 1.5)

    return period, _periodic_from_coef(rng, coef, period, amp, rng.uniform(1.5, 3.5),
                                       jitter=jitter, ampmod=ampmod)


def sig_sr(rng):
    period = _logu(rng, 15.0, 400.0)
    q = rng.uniform(6, 60)
    amp = rng.uniform(0.08, 1.2)
    beta = rng.uniform(1.0, 2.5)

    def fn(ts, lams):
        t_all = np.concatenate(ts)
        x = _ar_grid_process(rng, t_all, period / 40.0, "sho", period=period, q=q)
        out, i = [], 0
        for t, lam in zip(ts, lams):
            out.append(amp * _chromatic(lam, beta) * x[i : i + t.size])
            i += t.size
        return out

    fn.linewidth = 0.5 / (period * q)  # HWHM of the damped-oscillator line (c/d)
    return period, fn


def sig_rot(rng):
    period = _logu(rng, 0.15, 60.0)
    amp = _logu(rng, 0.008, 0.3)
    tau = max(period * _logu(rng, 1.5, 60.0), 3.0)
    r2 = rng.uniform(0, 0.7) if rng.random() < 0.6 else 0.0
    beta = rng.uniform(0.4, 1.5)
    seeds = rng.integers(1 << 31, size=4)
    t0 = rng.uniform(0, period)

    def fn(ts, lams):
        out = []
        for t, lam in zip(ts, lams):
            c = [_rff_process(np.random.default_rng(s), t, tau) for s in seeds]
            w = 2 * np.pi * (t - t0) / period
            sig = c[0] * np.cos(w) + c[1] * np.sin(w) + r2 * (c[2] * np.cos(2 * w)
                                                              + c[3] * np.sin(2 * w))
            out.append(0.5 * amp * _chromatic(lam, beta) * sig)
        return out

    fn.linewidth = 0.2 / tau  # HWHM of the spot-evolution line (c/d)
    return period, fn


def sig_ew(rng):
    period = float(np.clip(np.exp(rng.normal(np.log(0.37), 0.3)), 0.18, 1.3))
    a2 = -rng.uniform(0.02, 0.28)
    if SIM_VERSION >= 2:  # Rucinski (1993) envelope a4 in [a2 (0.125 - a2), 0]
        a4 = -rng.uniform(0.0, 1.0) * abs(a2) * (0.125 + abs(a2))
    else:
        a4 = rng.uniform(-0.25, 0.35) * abs(a2)
    a1 = rng.uniform(-0.12, 0.12) * abs(a2)
    b1 = rng.uniform(-0.06, 0.06) * abs(a2)
    beta_d = rng.uniform(-0.1, 0.3)
    beta_1 = rng.uniform(-1.0, 1.5)
    t0 = rng.uniform(0, period)
    lag = rng.normal(0, 0.003)

    def fn(ts, lams):
        out = []
        for t, lam in zip(ts, lams):
            ph = 2 * np.pi * ((t - t0) / period + lag)
            sc = _chromatic(lam, beta_d)
            s1 = _chromatic(lam, beta_1)
            flux = 1 + sc * (a2 * np.cos(2 * ph) + a4 * np.cos(4 * ph)) + s1 * sc * (
                a1 * np.cos(ph) + b1 * np.sin(ph))
            out.append(-2.5 * np.log10(np.clip(flux, 0.05, None)))
        return out

    return period, fn


def _circle_overlap(d, r_big, r_small):
    """Area of intersection of two circles with radii r_big, r_small at separation d."""
    d = np.asarray(d, float)
    R, r = np.broadcast_arrays(np.asarray(r_big, float), np.asarray(r_small, float))
    lo, hi = np.minimum(R, r), np.maximum(R, r)
    out = np.zeros(np.broadcast(d, R).shape)
    d, lo, hi = np.broadcast_arrays(d, lo, hi)
    full = d <= hi - lo
    out[full] = np.pi * lo[full] ** 2
    part = (~full) & (d < hi + lo)
    if part.any():
        dd, a, b = d[part], lo[part], hi[part]
        c1 = np.clip((dd * dd + a * a - b * b) / (2 * dd * a), -1, 1)
        c2 = np.clip((dd * dd + b * b - a * a) / (2 * dd * b), -1, 1)
        k = (-dd + a + b) * (dd + a - b) * (dd - a + b) * (dd + a + b)
        out[part] = a * a * np.arccos(c1) + b * b * np.arccos(c2) - 0.5 * np.sqrt(np.clip(k, 0, None))
    return out


def _blocked_fraction(d, r_star, r_occ, u=0.6, n_ann=5):
    """Fraction of a limb-darkened star's flux hidden by an opaque disc (annulus sum)."""
    rho = np.linspace(0, 1, n_ann + 1)[1:]
    mid = np.sqrt(np.clip(1 - (rho - 0.5 / n_ann) ** 2, 0, 1))
    inten = 1 - u * (1 - mid)
    total = 0.0
    blocked = 0.0
    prev_area = 0.0
    prev_ov = 0.0
    for j in range(n_ann):
        rj = rho[j] * r_star
        ov = _circle_overlap(d, rj, r_occ)
        area = np.pi * rj * rj
        blocked = blocked + inten[j] * (ov - prev_ov)
        total = total + inten[j] * (area - prev_area)
        prev_area, prev_ov = area, ov
    return blocked / total


def _binary_model(rng, kind):
    if kind == "EA":
        period = _logu(rng, 0.35, 60.0)
        r1 = _logu(rng, 0.04, 0.3)
        if rng.random() < 0.1:  # transit-like: tiny dark companion
            r2, t2_ratio = r1 * rng.uniform(0.05, 0.25), rng.uniform(0.05, 0.3)
        else:
            r2, t2_ratio = r1 * rng.uniform(0.35, 1.1), rng.uniform(0.35, 1.05)
        ecc = rng.uniform(0, 0.5) if (period > 1.5 and rng.random() < 0.4) else 0.0
        ell = rng.uniform(0.0, 1.5)
    elif kind == "EB":
        period = _logu(rng, 0.3, 6.0)
        r1 = rng.uniform(0.25, 0.42)
        r2, t2_ratio = r1 * rng.uniform(0.5, 1.0), rng.uniform(0.3, 0.9)
        ecc, ell = 0.0, rng.uniform(0.7, 1.5)
    else:  # ELL: non-eclipsing
        period = _logu(rng, 0.3, 30.0)
        r1 = rng.uniform(0.2, 0.45)
        r2, t2_ratio = r1 * rng.uniform(0.2, 0.9), rng.uniform(0.3, 1.0)
        ecc, ell = 0.0, rng.uniform(1.5, 4.0)
    t1 = rng.uniform(4000, 15000)
    t2 = t1 * t2_ratio
    omega = rng.uniform(0, 2 * np.pi)
    if kind == "ELL":
        b = (r1 + r2) * rng.uniform(1.05, 2.5)
    else:
        b = (r1 + r2) * rng.uniform(0.0, 0.92)
    cosi = min(b, 0.999)
    sin2i = 1 - cosi * cosi
    q = rng.uniform(0.2, 1.0)
    t0 = rng.uniform(0, period)
    ld = rng.uniform(0.3, 0.8)
    if SIM_VERSION >= 3:  # gravity darkening (unequal minima), Doppler beaming (unequal maxima)
        gd = rng.uniform(0.05, 0.4) * (1 if rng.random() < 0.5 else -1)
        beam = rng.uniform(0.0, 0.12) * (1 if rng.random() < 0.5 else -1)
    else:
        gd = beam = 0.0

    def fn(ts, lams):
        out = []
        for t, lam in zip(ts, lams):
            m_anom = 2 * np.pi * (((t - t0) / period) % 1.0)
            if ecc > 0:
                e_anom = m_anom.copy()
                for _ in range(8):
                    e_anom -= (e_anom - ecc * np.sin(e_anom) - m_anom) / (1 - ecc * np.cos(e_anom))
                nu = 2 * np.arctan2(np.sqrt(1 + ecc) * np.sin(e_anom / 2),
                                    np.sqrt(1 - ecc) * np.cos(e_anom / 2))
                sep = (1 - ecc * ecc) / (1 + ecc * np.cos(nu))
                arg = nu + omega
            else:
                sep = np.ones_like(m_anom)
                arg = m_anom + np.pi / 2  # primary eclipse at phase 0
            z = sep * np.sin(arg)  # >0: star 2 in front
            d = sep * np.sqrt(np.clip(1 - sin2i * np.sin(arg) ** 2, 0, None))
            j = _planck_ratio(lam, t2, t1)
            l1 = r1 * r1
            l2 = j * r2 * r2
            f1 = np.where(z > 0, 1 - _blocked_fraction(d, r1, r2, ld), 1.0)
            f2 = np.where(z <= 0, 1 - _blocked_fraction(d, r2, r1, ld), 1.0)
            flux = (l1 * f1 + l2 * f2) / (l1 + l2)
            ellip = ell * sin2i * (q * r1 ** 3 + r2 ** 3 / q) * 0.5
            flux = flux * (1 - ellip * (1 - np.cos(2 * arg)) / 2)
            refl = 0.15 * r2 * r2 * (1 - j) * sin2i
            flux = flux * (1 + refl * (1 - np.sin(arg)) / 2)
            if gd or beam:
                flux = flux * (1 - gd * ellip * np.sin(arg)) * (1 + beam * ellip * np.cos(arg))
            out.append(-2.5 * np.log10(np.clip(flux, 1e-3, None)))
        return out

    if SIM_VERSION >= 3 and kind == "ELL":
        # the physical ellipsoidal amplitude is often ~1e-5 mag (invisible); rescale to the
        # 0.008-0.15 mag range of catalogued ellipsoidal variables (e.g. OGLE ELL)
        ref = fn([t0 + np.linspace(0.0, period, 400, endpoint=False)], [551.0])[0]
        scale = _logu(rng, 0.008, 0.15) / max(float(np.ptp(ref)), 1e-9)
        fn_raw = fn

        def fn(ts, lams, fn_raw=fn_raw, scale=scale):
            return [scale * m for m in fn_raw(ts, lams)]

    return period, fn


def sig_ea(rng):
    return _binary_model(rng, "EA")


def sig_eb(rng):
    return _binary_model(rng, "EB")


def sig_ell(rng):
    return _binary_model(rng, "ELL")


def sig_generic(rng):
    period = _logu(rng, 0.03, 500.0)
    h = int(rng.integers(1, 10))
    alpha = rng.uniform(0.3, 3.0)
    k = np.arange(1, h + 1)
    coef = (k ** -alpha) * np.exp(2j * np.pi * rng.random(h)) * rng.uniform(0.3, 1.0, h)
    coef = _normalize_ptp(coef)
    amp = _logu(rng, 0.01, 1.5)
    return period, _periodic_from_coef(rng, coef, period, amp, rng.uniform(-0.5, 2.0))


SIGNALS = {
    "RRAB": sig_rrab, "RRC": sig_rrc, "RRD": sig_rrd, "CEP": sig_cep, "RVTAU": sig_rvtau,
    "DSCT": sig_dsct, "GDOR": sig_gdor, "MIRA": sig_mira, "SR": sig_sr, "ROT": sig_rot,
    "EW": sig_ew, "EA": sig_ea, "EB": sig_eb, "ELL": sig_ell, "GENERIC": sig_generic,
}


# --------------------------------------------------------------------------------------
# aperiodic processes: fn(rng, ts, lams) -> list of mag arrays
# --------------------------------------------------------------------------------------

def _shared(rng, ts, lams, x, amp, beta):
    out, i = [], 0
    for t, lam in zip(ts, lams):
        out.append(amp * _chromatic(lam, beta) * x[i : i + t.size])
        i += t.size
    return out


def nul_const(rng, ts, lams):
    if SIM_VERSION >= 2 and rng.random() < 0.35:
        # uncorrelated excess scatter: flickering faster than the cadence, or error bars that
        # grossly underestimate the scatter. Large scatter alone must not mean "periodic".
        amp = _logu(rng, 0.02, 1.0)
        beta = rng.uniform(-0.5, 1.5)
        tails = rng.random() < 0.3
        out = []
        for t, lam in zip(ts, lams):
            x = rng.standard_t(3, t.size) / np.sqrt(3) if tails else rng.normal(0, 1, t.size)
            out.append(amp * _chromatic(lam, beta) * x)
        return out
    return [np.zeros(t.size) for t in ts]


def nul_drw(rng, ts, lams):
    t_all = np.concatenate(ts)
    order = np.argsort(t_all)
    agn = SIM_VERSION >= 3 and rng.random() < 0.5
    tau = _logu(rng, 50, 2000) if agn else _logu(rng, 5, 1500)
    ts_sorted = t_all[order]
    x = np.empty(t_all.size)
    xs = np.empty(t_all.size)
    xs[0] = rng.normal()
    dt = np.diff(ts_sorted)
    a = np.exp(-dt / tau)
    e = rng.normal(size=dt.size) * np.sqrt(1 - a * a)
    for i in range(1, t_all.size):
        xs[i] = a[i - 1] * xs[i - 1] + e[i - 1]
    x[order] = xs
    if agn:  # quasar-like: 0.08-0.5 mag, bluer bands more variable
        return _shared(rng, ts, lams, x, _logu(rng, 0.08, 0.5), rng.uniform(0.5, 1.5))
    return _shared(rng, ts, lams, x, _logu(rng, 0.03, 0.5), rng.uniform(0.0, 1.2))


def nul_rednoise(rng, ts, lams):
    x = _powerlaw_noise(rng, np.concatenate(ts), rng.uniform(1.0, 3.0))
    return _shared(rng, ts, lams, x, _logu(rng, 0.01, 0.6), rng.uniform(0.0, 1.5))


def nul_lowq(rng, ts, lams):
    period = _logu(rng, 2.0, 400.0)
    x = _ar_grid_process(rng, np.concatenate(ts), period / 40.0, "sho", period=period,
                         q=rng.uniform(0.3, 2.0))
    return _shared(rng, ts, lams, x, _logu(rng, 0.02, 0.8), rng.uniform(0.3, 2.0))


def _events(rng, t_all, n, shape, width_rng, amp_rng):
    x = np.zeros(t_all.size)
    for _ in range(n):
        tc = rng.uniform(t_all.min() - 5, t_all.max() + 5)
        w = _logu(rng, *width_rng)
        a = _logu(rng, *amp_rng)
        u = (t_all - tc) / w
        if shape == "gauss":
            x += a * np.exp(-0.5 * u * u)
        else:  # fred: fast rise, exponential decay
            x += a * np.where(u >= 0, np.exp(-np.maximum(u, 0)), np.exp(8 * np.minimum(u, 0)))
    return x


def nul_yso(rng, ts, lams):
    t_all = np.concatenate(ts)
    n = int(rng.integers(1, 25))
    sign = 1.0 if rng.random() < 0.6 else -1.0  # dips (fainter) or bursts
    x = sign * _events(rng, t_all, n, "gauss", (0.3, 15.0), (0.05, 1.0))
    if rng.random() < 0.5:
        x += 0.3 * _ar_grid_process(rng, t_all, 0.5, "ou", tau=_logu(rng, 1, 30)) * _logu(rng, 0.02, 0.3)
    return _shared(rng, ts, lams, x, 1.0, rng.uniform(0.3, 1.5))


def nul_flare(rng, ts, lams):
    t_all = np.concatenate(ts)
    x = -_events(rng, t_all, int(rng.integers(1, 30)), "fred", (0.005, 0.3), (0.05, 2.0))
    return _shared(rng, ts, lams, x, 1.0, rng.uniform(1.0, 3.0))


def nul_outburst(rng, ts, lams):
    t_all = np.concatenate(ts)
    t0, t1 = t_all.min(), t_all.max()
    rec = _logu(rng, 15, 300)
    x = np.zeros(t_all.size)
    tc = t0 - rng.uniform(0, rec)
    amp = rng.uniform(1.0, 5.0)
    while tc < t1 + 10:
        dur = rng.uniform(1.5, 12)
        decay = rng.uniform(1, 6)
        a = amp * rng.uniform(0.7, 1.1)
        u = t_all - tc
        prof = np.where(u < 0, np.exp(np.minimum(u, 0) / 0.5),
                        np.where(u < dur, 1.0, np.exp(-np.maximum(u - dur, 0) / decay)))
        x -= a * prof
        tc += rec * max(0.2, 1 + rng.normal(0, 0.35))
    return _shared(rng, ts, lams, x, 1.0, rng.uniform(0.0, 1.0))


def nul_microlens(rng, ts, lams):
    t_all = np.concatenate(ts)
    te = _logu(rng, 3, 150)
    u0 = rng.uniform(0.01, 1.0)
    tc = rng.uniform(t_all.min(), t_all.max())
    fs = rng.uniform(0.1, 1.0)
    u = np.sqrt(u0 ** 2 + ((t_all - tc) / te) ** 2)
    mag = (u * u + 2) / (u * np.sqrt(u * u + 4))
    x = -2.5 * np.log10(fs * mag + 1 - fs)
    return _shared(rng, ts, lams, x, 1.0, 0.0)


def nul_trend(rng, ts, lams):
    t_all = np.concatenate(ts)
    s = (t_all - t_all.min()) / max(np.ptp(t_all), 1e-9)
    kind = rng.random()
    if kind < 0.4:
        x = s - 0.5
    elif kind < 0.7:
        x = (s - rng.uniform(0, 1)) ** 2
    else:
        x = 1 / (1 + np.exp(-(s - rng.uniform(0.2, 0.8)) / rng.uniform(0.01, 0.2)))
    return _shared(rng, ts, lams, x, rng.uniform(-1, 1) * _logu(rng, 0.02, 1.0), rng.uniform(-0.5, 1.0))


def nul_systematic(rng, ts, lams, sigma=0.02):
    periods = [SIDEREAL_DAY, 1.0, LUNAR, YEAR, YEAR / 2]
    if SIM_VERSION >= 2:  # moonlight systematics recur at both lunar months (ZTF, S82)
        periods += [SIDEREAL_MONTH, LUNAR, SIDEREAL_MONTH]
    period = periods[rng.integers(0, len(periods))]
    t0 = rng.uniform(0, period)
    amp = sigma * rng.uniform(0.5, 3.0)
    if SIM_VERSION >= 2 and period > 20 and rng.random() < 0.5:  # spiky moon passages
        w = rng.uniform(0.05, 0.2)
        return [amp * 2 * np.exp(-0.5 * (((t - t0) / period + 0.5) % 1.0 - 0.5) ** 2 / w ** 2)
                for t in ts]
    return [amp * np.sin(2 * np.pi * (t - t0) / period) for t in ts]


NULLS = {
    "CONST": nul_const, "DRW": nul_drw, "REDNOISE": nul_rednoise, "LOWQ": nul_lowq,
    "YSO": nul_yso, "FLARE": nul_flare, "OUTBURST": nul_outburst, "MICROLENS": nul_microlens,
    "TREND": nul_trend, "SYSTEMATIC": nul_systematic,
}


# --------------------------------------------------------------------------------------
# noise
# --------------------------------------------------------------------------------------

def _add_noise(rng, ts, mags, lams):
    base = _logu(rng, 0.003, 0.25)
    ys, dys = [], []
    s_true = _logu(rng, 0.75, 1.6) if rng.random() < 0.7 else 1.0
    out_frac = rng.uniform(0, 0.03) if rng.random() < 0.5 else 0.0
    night_sig = rng.uniform(0, 0.6) if rng.random() < 0.5 else 0.0
    drift_amp = _logu(rng, 0.002, 0.03) if rng.random() < 0.4 else 0.0
    step_amp = rng.normal(0, 0.03) if rng.random() < 0.15 else 0.0
    t_all = np.concatenate(ts)
    step_t = rng.uniform(t_all.min(), t_all.max()) if t_all.size else 0.0
    for t, m, lam in zip(ts, mags, lams):
        sb = base * rng.uniform(0.7, 1.6) * (1.3 if lam < 420 else 1.0)
        sig = sb * np.exp(rng.normal(0, 0.25, t.size))
        # fainter -> noisier (photon noise), only matters for large amplitudes
        sig = sig * 10 ** (0.2 * np.clip(m - np.median(m), -2, 4))
        sig = np.clip(sig, 0.001, 2.0)
        noise = rng.normal(0, 1, t.size) * sig * s_true
        if night_sig > 0:
            nid = np.floor(t).astype(np.int64)
            uniq, inv = np.unique(nid, return_inverse=True)
            noise += rng.normal(0, night_sig * sb, uniq.size)[inv]
        if out_frac > 0:
            o = rng.random(t.size) < out_frac
            amp = sig[o] * rng.uniform(4, 15, o.sum())
            sgn = np.where(rng.random(o.sum()) < 0.75, 1.0, -1.0)
            noise[o] += sgn * amp
        if drift_amp > 0:
            noise += drift_amp * _rff_process(rng, t, _logu(rng, 100, 800))
        if step_amp:
            noise += np.where(t > step_t, step_amp, 0.0)
        ys.append(m + noise)
        dys.append(sig)
    return ys, dys, base


def _censor(rng, ts, ys, dys):
    """v2 nuisance: survey detection limit (faint points dropped or replaced by noisy
    limit-level values with large errors) and bright-end saturation (flattened maxima)."""
    faint = rng.random() < 0.3
    sat = rng.random() < 0.1
    if not (faint or sat):
        return ts, ys, dys
    q_lim, p_drop = rng.uniform(0.5, 0.95), rng.uniform(0.0, 1.0)
    q_sat = rng.uniform(0.03, 0.3)
    s_lim, e_lim = rng.uniform(0.1, 0.4), rng.uniform(0.15, 0.5)
    out_t, out_y, out_e = [], [], []
    for t, y, e in zip(ts, ys, dys):
        t, y, e = t.copy(), y.copy(), e.copy()
        if faint and t.size > 20:
            lim = np.quantile(y, q_lim)
            below = y > lim
            drop = below & (rng.random(t.size) < p_drop)
            rep = below & ~drop
            y[rep] = lim + np.abs(rng.normal(0, s_lim, rep.sum())) * 0.5 + rng.normal(0, s_lim, rep.sum())
            e[rep] = e_lim * np.exp(rng.normal(0, 0.2, rep.sum()))
            if (~drop).sum() >= 5:
                t, y, e = t[~drop], y[~drop], e[~drop]
        if sat and t.size > 20:
            ms = np.quantile(y, q_sat)
            br = y < ms
            y[br] = ms + rng.normal(0, 0.03, br.sum())
        out_t.append(t)
        out_y.append(y)
        out_e.append(e)
    return out_t, out_y, out_e


# --------------------------------------------------------------------------------------
# top level
# --------------------------------------------------------------------------------------

def _instrument_v4(rng, cad, ts, ys, dys):
    if cad == "TESS" and rng.random() < 0.55:
        # Scattered light around downlinks and brief pointing disturbances.
        t, y = ts[0], ys[0]
        phase = (t + rng.uniform(-1, 1)) % 13.7
        y += rng.choice([-1, 1]) * _logu(rng, 0.003, 0.4) * np.exp(-phase / rng.uniform(0.2, 3))
        dt = (t + rng.random()) % rng.uniform(2, 6)
        y += rng.normal(0, 0.04) * np.exp(-dt / 0.045)
        bad = rng.random(len(t)) < rng.uniform(0, 0.01)
        y[bad] += rng.standard_t(3, bad.sum()) * _logu(rng, 0.05, 1)
    if cad == "LSST" and max(np.sum(t < 14) for t in ts) >= 12:
        for i, (t, y, e) in enumerate(zip(ts, ys, dys)):
            # Approximate difference-image selection only outside the campaign.
            keep = (t < 14) | (np.abs(y - np.median(y)) > 5 * e)
            if keep.sum() >= 5:
                ts[i], ys[i], dys[i] = t[keep], y[keep], e[keep]


def _draw_cadence(rng, cadence=None):
    for _ in range(50):
        name = cadence or CADENCES[rng.choice(len(CADENCES), p=CADENCE_WEIGHTS)]
        ts, lams = CADENCE_FUNCS[name](rng)
        ts = [_subsample(rng, np.asarray(t, float), MAX_POINTS_PER_BAND) for t in ts]
        keep = [i for i, t in enumerate(ts) if t.size >= 5]
        ts = [ts[i] for i in keep]
        lams = [lams[i] for i in keep]
        n_tot = sum(t.size for t in ts)
        if ts and n_tot >= 15:
            if n_tot > MAX_POINTS_TOTAL:
                frac = MAX_POINTS_TOTAL / n_tot
                ts = [_subsample(rng, t, max(5, int(t.size * frac))) for t in ts]
            t_all = np.concatenate(ts)
            if np.ptp(t_all) > 2.0:
                order = np.argsort(lams)
                return name, [ts[i] for i in order], [lams[i] for i in order]
    raise RuntimeError("cadence draw failed")


def simulate(rng: np.random.Generator, periodic: bool | None = None, cls: str | None = None,
             cadence: str | None = None, f_max_choices=(10.0, 25.0, 50.0)) -> LightCurveSim:
    """Draw one light curve from the training prior."""
    if periodic is None:
        periodic = rng.random() < 0.5
    cad, ts, lams = _draw_cadence(rng, cadence)
    t_all = np.concatenate(ts)
    t_span = float(np.ptp(t_all))
    meta: dict = {}
    if periodic:
        names = list(PERIODIC_WEIGHTS)
        w = np.array([PERIODIC_WEIGHTS[n] for n in names], float)
        for attempt in range(40):
            name = cls or names[rng.choice(len(names), p=w / w.sum())]
            period, fn = SIGNALS[name](rng)
            f_true = 1.0 / period
            admissible = [fm for fm in f_max_choices if f_true <= 0.95 * fm]
            if period <= t_span / 1.5 and admissible:
                break
            if attempt > 20:
                cls = None
        else:
            # fall back to an aperiodic curve rather than an impossible label
            return simulate(rng, periodic=False, cadence=cad)
        times = ts
        if SIM_VERSION >= 4:
            meta["secondary"] = getattr(fn, "secondary", ())
            if rng.random() < 0.15 and t_span > 10 * period:
                # f_true is the mid-baseline frequency. Phase in cycles is
                # f_true * dt + 0.5 * fdot * dt**2, with at most 0.25 cycles at an end.
                fdot = rng.uniform(-2, 2) / t_span**2
                mid = (t_all.min() + t_all.max()) / 2
                times = [t + 0.5 * fdot * period * (t - mid)**2 for t in ts]
                meta["fdot"] = fdot
        mags = fn(times, lams)
        # nuisance variability on top of periodic signals
        if rng.random() < 0.15:
            amp_sig = np.median([np.ptp(m) for m in mags])
            extra = nul_rednoise(rng, ts, lams)
            sc = rng.uniform(0.05, 0.4) * amp_sig / max(np.median([np.std(e) for e in extra]), 1e-9)
            mags = [m + sc * e for m, e in zip(mags, extra)]
        if rng.random() < 0.1:
            mags = [m + e for m, e in zip(mags, nul_trend(rng, ts, lams))]
        f_max = float(rng.choice(admissible))
        meta["period"] = period
        meta["linewidth"] = float(getattr(fn, "linewidth", 0.0))
    else:
        names = list(APERIODIC_WEIGHTS)
        w = np.array([APERIODIC_WEIGHTS[n] for n in names], float)
        if SIM_VERSION >= 3 and cad in ("GAIA", "LSST"):  # sparse: red noise mimics periods
            w[names.index("DRW")] *= 2.5
            w[names.index("REDNOISE")] *= 1.5
        name = cls or names[rng.choice(len(names), p=w / w.sum())]
        mags = NULLS[name](rng, ts, lams)
        f_true = float("nan")
        f_max = float(rng.choice(f_max_choices))
    mean_mag = rng.uniform(10, 19)
    offs = rng.normal(0, 0.5, len(ts))
    ys, dys, base = _add_noise(rng, ts, mags, lams)
    if name == "SYSTEMATIC":  # rescale the systematic to the drawn noise level
        sysm = nul_systematic(rng, ts, lams, sigma=base)
        ys = [y - m + s for y, m, s in zip(ys, mags, sysm)]
    if SIM_VERSION >= 2:
        if name != "SYSTEMATIC" and rng.random() < 0.08:  # weak lunar systematic on anything
            sysm = nul_systematic(rng, ts, lams, sigma=base)
            ys = [y + s_ for y, s_ in zip(ys, sysm)]
        ts, ys, dys = _censor(rng, ts, ys, dys)
    if SIM_VERSION >= 4:
        _instrument_v4(rng, cad, ts, ys, dys)
    t = np.concatenate(ts)
    y = np.concatenate([yy + mean_mag + o for yy, o in zip(ys, offs)])
    dy = np.concatenate(dys)
    band = np.concatenate([np.full(tt.size, j) for j, tt in enumerate(ts)])
    t = t + rng.uniform(2.45e6, 2.461e6)
    meta.update(f_max=f_max, noise=base, n_bands=len(ts))
    return LightCurveSim(t=t, y=y.astype(np.float64), dy=dy.astype(np.float64),
                         band=band.astype(np.int64), lam=np.asarray(lams, float),
                         periodic=bool(periodic), f_true=float(f_true), cls=CLASS_ID[name],
                         cadence=cad, meta=meta)
