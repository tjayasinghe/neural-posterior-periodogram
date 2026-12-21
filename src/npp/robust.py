"""Local Student-t Fourier fits for NPP v4. Times in days, phases in cycles."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from numba.extending import register_jitable

NU = 4.0


@dataclass
class Fit:
    f: float
    fdot: float
    sigma: float
    residual: np.ndarray
    deviance: float
    gain: float
    drift_gain: float
    downweighted: int
    band_support: int = 0
    guarded: bool = False


def _basis(phase, h):
    k = (2 * np.pi) * np.arange(1, h + 1)
    angle = phase[:, None] * k
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack((np.ones(len(phase)), c, s)), c, s, k


@register_jitable
def _solve(x, y, w):
    xtw = x.T * w
    normal = xtw @ x
    ridge = 1e-9 * np.trace(normal)
    for i in range(len(normal)):
        normal[i, i] += ridge
    return np.linalg.solve(normal, xtw @ y)


@register_jitable
def _loss(resid, err):
    return (NU + 1) * np.log1p((resid / err)**2 / NU).sum()


def _scale(r, err):
    z = r / err
    return max(1e-5, 1.4826 * np.median(np.abs(z - np.median(z))))


def _data(lc, f, h):
    # Fit a common standardized residual scale per band once. Keep it fixed for
    # comparisons of nested models. Limit the leverage of optimistic error bars.
    span = np.ptp(lc.t)
    u = np.asarray((lc.t - lc.t.min()) / span - 0.5, dtype=np.float64)
    bands = []
    for b in np.unique(lc.band):
        ids = np.flatnonzero(lc.band == b)
        y = np.asarray(lc.y[ids], dtype=np.float64)
        y = y - np.median(y)
        err = np.asarray(lc.dy[ids], dtype=np.float64)
        err = np.maximum(err, 0.2 * np.median(err) + 1e-6)
        order = max(0, min(h, (len(y) - 2) // 4))
        x = _basis(f * span * u[ids], order)[0]
        r = y - x @ _solve(x, y, err**-2)
        bands.append((ids, y, err * _scale(r, err), order))
    return u, bands


@njit(cache=True)
def _project(phase, jac, ids, y, err, order, w, residual, hess, rhs):
    """Single-band IRLS step. Reuse the normal matrix for the projected derivatives."""
    n = len(ids)
    x = np.ones((n, 2 * order + 1))
    for i in range(n):
        angle = 2 * np.pi * phase[ids[i]]
        c, s = np.cos(angle), np.sin(angle)
        a, b = c, s
        for k in range(1, order + 1):
            x[i, k], x[i, k + order] = a, b
            a, b = a*c - b*s, b*c + a*s
    xtw = x.T * w
    normal = xtw @ x
    ridge = 1e-9 * np.trace(normal)
    for i in range(len(normal)):
        normal[i, i] += ridge
    beta = np.linalg.solve(normal, xtw @ y)
    r = y - x @ beta
    d = np.empty((n, len(rhs)))
    for i in range(n):
        slope = 0.
        for k in range(1, order + 1):
            slope += k * (x[i, k] * beta[k + order] - x[i, k + order] * beta[k])
        for j in range(len(rhs)):
            d[i, j] = 2 * np.pi * slope * jac[ids[i], j]
    d -= x @ np.linalg.solve(normal, xtw @ d)
    count, dev = 0, 0.
    for i in range(n):
        residual[ids[i]] = r[i]
        for a in range(len(rhs)):
            wd = w[i] * d[i, a]
            rhs[a] += wd * r[i]
            for b in range(len(rhs)):
                hess[a, b] += wd * d[i, b]
        z2 = (r[i] / err[i])**2
        dev += (NU + 1) * np.log1p(z2 / NU)
        factor = (NU + 1) / (NU + z2)
        count += factor < 0.25
        w[i] = factor / err[i]**2
    return dev, count


def _profile(u, bands, cycles, start, drift, fast=False, fixed=False):
    # Variable projection: eliminate each band's linear Fourier coefficients
    # from the frequency/drift normal equations. IRLS uses the t score.
    jac = np.column_stack((u, 0.5 * u**2)) if drift else u[:, None]
    pars = np.zeros(jac.shape[1])
    pars[0] = start
    weights = [err**-2 for _, _, err, _ in bands]
    best = None
    for iteration in range(9):
        phase = cycles * u + jac @ pars
        hess = np.zeros((len(pars), len(pars)))
        rhs = np.zeros(len(pars))
        residual = np.empty_like(u)
        dev, outliers = 0.0, 0
        for j, (ids, y, err, order) in enumerate(bands):
            if fast:
                loss, count = _project(phase, jac, ids, y, err, order, weights[j],
                                       residual, hess, rhs)
                dev += loss
                outliers += count
                continue
            x, c, s, k = _basis(phase[ids], order)
            w = weights[j]
            beta = _solve(x, y, w)
            r = y - x @ beta
            residual[ids] = r
            dev += _loss(r, err)
            factor = (NU + 1) / (NU + (r / err)**2)
            weights[j] = factor / err**2
            outliers += np.count_nonzero(factor < 0.25)
            slope = c @ (k * beta[1 + order:]) - s @ (k * beta[1:1 + order])
            d = slope[:, None] * jac[ids]
            d -= x @ _solve(x, d, w)
            hess += (d.T * w) @ d
            rhs += (d.T * w) @ r
        if fixed and iteration >= 3 and dev >= best[0] * (1 - 1e-10):
            break
        if best is None or dev < best[0]:
            best = (dev, pars.copy(), residual, hess, outliers)
        if fixed:
            # Keep the full-baseline Fourier frequency. With few cycles,
            # reweighting individual cycles can move the apparent period.
            continue
        if np.linalg.cond(hess) > 1e10 or hess[0, 0] <= 1e-12:
            break
        step = np.linalg.solve(hess, rhs)
        if iteration >= 3 and np.max(np.abs(step)) < 1e-8:
            break
        pars += step
        pars[0] = np.clip(pars[0], -0.2, 0.2)
        if drift:
            pars[1] = np.clip(pars[1], -2, 2)
    return best


def _band_step(u, bands, cycles, h):
    """Allow a short-baseline correction only with replicated direction and size.

    Use the same time origin and frequency units in every passband. Require
    five observations per Fourier coefficient and the full requested order.
    A band with weak coverage cannot establish support on its own.
    """
    usable = [b for b in bands if b[3] == h and len(b[0]) >= 5 * (2*h + 1)]
    if h < 1 or len(usable) < 2:
        return None, len(usable)
    shifts, variances = [], []
    for band in usable:
        _, pars, _, info, _ = _profile(u, [band], cycles, 0, False, fast=True)
        step = pars[0]
        if not (0 < abs(step) < 0.2 and np.isfinite(info[0, 0]) and info[0, 0] > 1e-12):
            return None, len(usable)
        var = 1 / info[0, 0]
        for other, other_var in zip(shifts, variances):
            if step * other <= 0 or (step - other)**2 > 9 * (var + other_var):
                return None, len(usable)
        shifts.append(step)
        variances.append(var)
    joint = _profile(u, bands, cycles, 0, False, fast=True)
    step = joint[1][0]
    if not (abs(step) < 0.2 and step * shifts[0] > 0):
        return None, len(usable)
    return joint, len(usable)


def fit_signal(lc, f, h, drift=True, *, fast=False, consensus=False):
    """Local fit at the midpoint. A positive gain favors the more complex model.

    Both gains are changes in -2 log likelihood less a BIC parameter penalty.
    Drift is constrained to a quarter cycle at each edge around the midpoint.
    """
    span = np.ptp(lc.t)
    u, bands = _data(lc, f, h)
    cycles, n = f * span, len(u)
    guarded = fast and cycles < 10
    fit, support = None, 0
    if guarded and consensus:
        fit, support = _band_step(u, bands, cycles, h)
        guarded = fit is None
    if fit is None:
        fit = _profile(u, bands, cycles, 0, False, fast, fixed=guarded)
    drift_gain = 0.0
    if drift and n >= 40 and cycles >= 10:
        alt = _profile(u, bands, cycles, fit[1][0], True, fast)
        drift_gain = fit[0] - alt[0] - np.log(n)
        if (drift_gain > 10 and abs(alt[1][1]) < 2
                and np.linalg.cond(alt[3]) < 1e6):
            fit = alt
    dev, params, residual, hess, outliers = fit
    sigma = (np.sqrt(np.linalg.inv(hess)[0, 0]) / span
             if hess[0, 0] > 1e-12 and np.linalg.cond(hess) < 1e10 else np.inf)
    null = 0.
    for _, y, err, _ in bands:
        center = 0.
        for _ in range(5):
            weights = 1 / (NU * err**2 + (y - center)**2)
            center = (weights @ y) / weights.sum()
        null += _loss(y - center, err)
    extra = sum(2 * order for _, _, _, order in bands) + len(params)
    return Fit(f + params[0] / span, params[1] / span**2 if len(params) == 2 else 0.0,
               sigma, residual, dev, null - dev - extra * np.log(n), drift_gain, outliers,
               support, guarded)


def _shape_loss(design, y, err):
    w = err**-2
    for _ in range(5):
        r = y - design @ _solve(design, y, w)
        w = (NU + 1) / (NU + (r / err)**2) / err**2
    return _loss(r, err)


_compiled_loss = njit(cache=True)(_shape_loss)


def odd_evidence(lc, orbital_f, h, fdot=0.0, *, fast=False):
    """BIC improvement over a symmetric double wave at the *same* frequency.

    The restricted model drops only odd harmonics. Profile Student-t fits of
    the two shapes use identical errors and even harmonics in each band.
    """
    u, bands = _data(lc, orbital_f, 2 * min(4, h))
    t = np.ptp(lc.t) * u
    phase = orbital_f * t + 0.5 * fdot * t**2
    gain, added = 0.0, 0
    for ids, y, err, order in bands:
        if order < 2:
            continue
        x = _basis(phase[ids], order)[0]
        even = np.r_[True, np.tile(np.arange(1, order + 1) % 2 == 0, 2)]
        for design, sign in ((x[:, even], 1), (x, -1)):
            if fast:
                gain += sign * _compiled_loss(np.ascontiguousarray(design), y, err)
            else:
                gain += sign * _shape_loss(design, y, err)
        added += np.count_nonzero(~even)
    return float(gain - added * np.log(len(t))) if added else None
