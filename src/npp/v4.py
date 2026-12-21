"""NPP v4 inference. The selector is shared across all resolutions and residuals."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.special import expit

from .infer import QP_IDS, _apply_refinement, predict
from .refine_gpu import refine_batch
from .robust import fit_signal, odd_evidence
from .sim import CLASSES, SIDEREAL_DAY
from .spectral import cuda_available, prepare


def alternate_view(lc, p_detected):
    """Propose a second search from cadence and robust scatter alone."""
    keep = np.ones(lc.t.size, bool)
    for b in np.unique(lc.band):
        sel = lc.band == b
        delta = np.abs(lc.y[sel] - np.median(lc.y[sel]))
        scale = max(1.4826 * np.median(delta), np.median(lc.dy[sel]))
        keep[sel] = delta <= 8 * scale
    if keep.sum() < 10 or np.ptp(lc.t[keep]) * lc.f_max < 3:
        return None
    clean = replace(lc, t=lc.t[keep], y=lc.y[keep], dy=lc.dy[keep], band=lc.band[keep])
    # Avoid smoothing the fastest allowed signal across more than 0.35 cycles.
    width = min(10 / 1440, 0.35 / lc.f_max)
    bins = np.rint((clean.t - clean.t.min()) / width).astype(np.int64)
    keys, group, counts = np.unique(bins * 3 + clean.band, return_inverse=True, return_counts=True)
    if 10 <= keys.size <= 0.85 * len(clean.t):
        def mean(x):
            return np.bincount(group, weights=x) / counts

        # Treat closely spaced measurements as correlated. Keep typical error
        # as a relative weight instead of giving each burst its full multiplicity.
        t = mean(clean.t)
        if np.ptp(t) >= 0.2 and np.ptp(t) * lc.f_max >= 3:
            return "binned", replace(clean, t=t, y=mean(clean.y), dy=mean(clean.dy), band=keys % 3)
    # Never trim isolated eclipses out of a secure primary detection.
    if not keep.all() and p_detected < 0.5:
        return "trimmed", clean
    return None


def _pairs(lc, result, mode, fast=False):
    """Conditional P/2, P, 2P interpretations given the selected frequency family.

    Use the class head as a binary prior, neural candidate masses as relative
    orbital support, and the odd-harmonic BIC to test photometric repetition.
    The normalized scores are heuristic, not a second calibrated posterior.
    """
    p = mode["period"]
    f = mode["f"]
    binary = sum(result["class_prob"][name] for name in ("EA", "EB", "EW", "ELL"))
    weights = []
    for factor in (1, 2):
        select = np.abs(result["freqs"] - f / factor) * result["t_span"] < 0.6
        weights.append(float(result["cand_prob"][select].sum()))
    weights[0] = max(weights[0], mode["prob"])
    total = sum(weights)
    if total <= 0:
        return []
    pairs = [dict(photometric=p, orbital=None, weight=max(0.0, 1 - binary))]
    for factor, mass in enumerate(weights, 1):
        if not mass:
            continue
        score = odd_evidence(lc, f / factor, mode["n_harm"], mode["fdot"] / factor, fast=fast)
        long = expit(0.5 * score) if score is not None else 0.5
        for ratio, fraction in ((1, long), (0.5, 1 - long)):
            pairs.append(dict(photometric=p * factor * ratio, orbital=p * factor,
                              weight=float(binary * mass / total * fraction), odd_delta_bic=score))
    return sorted(pairs, key=lambda r: -r["weight"])


def update_mode(lc, mode, drift=True, *, fast=False, consensus=False):
    """Refine the leading mode and propagate its new frequency to derived quantities."""
    fit = fit_signal(lc, mode["f"], mode["n_harm"], drift, fast=fast, consensus=consensus)
    if fast:
        mode.update(fourier_f=mode["f"], cycle_guard=bool(fit.guarded))
    if consensus:
        mode["eligible_bands"] = fit.band_support
        mode["band_consensus"] = fit.band_support >= 2 and not fit.guarded
    if not (0 < fit.f <= lc.f_max and np.isfinite(fit.sigma) and fit.gain > 0):
        return None
    # Retain the original conditional bootstrap/jackknife as a floor. Add
    # RMS frequency evolution over the observing interval, not an error on fdot.
    evolution = abs(fit.fdot) * np.ptp(lc.t) / np.sqrt(12)
    sigma = float(np.hypot(max(fit.sigma, mode["sigma_f"]), evolution))
    mode.update(f=float(fit.f), fdot=float(fit.fdot), sigma_f=sigma, period=1 / fit.f,
                period_err=sigma / fit.f**2, period_dot=-fit.fdot / fit.f**2,
                drift_delta_bic=float(fit.drift_gain), sigma_evolution=float(evolution),
                sigma_student=float(fit.sigma), student_gain=float(fit.gain),
                downweighted=int(fit.downweighted))
    return fit


def _independent(f, previous, span):
    for g in previous:
        # Exclude unresolved peaks, low-order harmonics, and daily aliases.
        if any(abs(f - g * ratio) * span < 1 for ratio in
               (1, 2, 3, 4, 5, 6, 1 / 2, 1 / 3, 1 / 4, 2 / 3, 1.5)):
            return False
        for n in (1, 2):
            if min(abs(abs(f - g) - n / SIDEREAL_DAY), abs(f + g - n / SIDEREAL_DAY)) * span < 1:
                return False
    return True


def _finish(rows, views, device, n_boot, discarded=None, prepared=None):
    """Refine only surviving modes. Keep the raw top period for diagnostics.

    Pool across spectral chunks to reduce padding and kernel launches. Resample
    only the top mode of the chosen view, as in the original posterior.
    """
    def observations(lc):
        if prepared is not None:
            return prepared[id(lc)]
        return prepare(lc.t, lc.y, lc.dy, lc.band, lc.lam, lc.f_max)

    jobs = []
    for i, (lc, r) in enumerate(zip(views, rows, strict=True)):
        if not r["modes"]:
            continue
        p = observations(lc)
        qp = float(np.sum([r["class_prob"][CLASSES[k]] for k in QP_IDS], dtype=np.float32))
        for j, m in enumerate(r["modes"]):
            jobs.append((p, m, j == 0 and n_boot > 0, qp))
        if discarded and i in discarded:
            raw, original = discarded[i]
            if original["modes"]:
                p = observations(raw)
                jobs.append((p, original["modes"][0], False, 0.))
    if prepared is not None:
        prepared.clear()
    if not jobs:
        return
    out = refine_batch([job[0] for job in jobs], np.array([m["f_nn"] for _, m, _, _ in jobs]),
                       uncert=np.array([job[2] for job in jobs]), n_boot=n_boot, device=device,
                       fallback_sigma=np.array([m["sigma_nn"] for _, m, _, _ in jobs]),
                       max_padded_points=196608, fused=prepared is not None,
                       fast=str(device).startswith("cuda") and cuda_available())
    for q, (_, m, _, qp) in enumerate(jobs):
        _apply_refinement(m, out, q, qp)
        m.update(period=1 / m["f"], period_err=m["sigma_f"] / m["f"]**2)
    for i, r in enumerate(rows):
        if r["modes"]:
            top = r["modes"][0]
            r.update(best_period=top["period"], best_period_err=top["period_err"])
            if discarded is not None:
                raw = discarded[i][1] if i in discarded else r
                r["raw_period"] = raw["modes"][0]["period"] if raw["modes"] else np.nan


def _prewhiten(model, results, residuals, steps, device, batch_size, fast, consensus, fused):
    """Iteratively subtract accepted fits. The residual detection score is conditional."""
    for _ in range(steps):
        if not residuals:
            break
        prepared = {} if fused else None
        guesses = predict(model, list(residuals.values()), device=device, batch_size=batch_size,
                          n_modes=3, n_boot=0, do_refine=not fast, _prepared=prepared)
        if fast:
            for guess in guesses:
                guess["modes"] = [m for m in guess["modes"]
                                  if guess["p_detected"] > 0.5 and m["prob"] >= 0.1]
            _finish(guesses, residuals.values(), device, 0, prepared=prepared)
        remaining = {}
        for (i, lc), guess in zip(residuals.items(), guesses):
            if guess["p_detected"] <= 0.5:
                continue
            r = results[i]
            prior = [r["modes"][0]["f"]] + [s["f"] for s in r["secondary"]]
            for m in guess["modes"]:
                if m["prob"] < 0.1 or not _independent(m["f"], prior, r["t_span"]):
                    continue
                fit = update_mode(lc, m, drift=False, fast=fast, consensus=consensus)
                if fit and fit.gain > 10 and _independent(fit.f, prior, r["t_span"]):
                    m["residual_p_detected"] = guess["p_detected"]
                    r["secondary"].append(m)
                    remaining[i] = replace(lc, y=fit.residual)
                    break
        residuals = remaining


def predict_v4(model, lcs, device="cuda", batch_size=64, n_modes=5, n_boot=30,
               adaptive=True, drift=True, max_secondary=2, search_all=False):
    """Search raw and cadence-adapted observations, then fit the selected top mode.

    Returns the v3 fields plus view, searched_freqs, period_pairs, reference_time
    and secondary. The modes/cand_prob fields are for the selected view only.
    By default residual searches target predicted multi-mode pulsators. Set
    search_all=True for every secure detection or max_secondary=0 to disable.
    """
    return _predict(model, lcs, device, batch_size, n_modes, n_boot, adaptive,
                    drift, max_secondary, search_all, fast=False)


def predict_v41(model, lcs, device="cuda", batch_size=64, n_modes=5, n_boot=30,
                adaptive=True, drift=True, max_secondary=2, search_all=False):
    """v4.1 with v4 weights, deferred refinement and a fixed frequency below ten cycles."""
    return _predict(model, lcs, device, batch_size, n_modes, n_boot, adaptive,
                    drift, max_secondary, search_all, fast=True)


def predict_v42(model, lcs, device="cuda", batch_size=64, n_modes=5, n_boot=30,
                adaptive=True, drift=True, max_secondary=2, search_all=False):
    """v4.1 with cross-band support for short-baseline frequency adjustments."""
    return _predict(model, lcs, device, batch_size, n_modes, n_boot, adaptive,
                    drift, max_secondary, search_all, fast=True, consensus=True)


def predict_v43(model, lcs, device="cuda", batch_size=64, n_modes=5, n_boot=30,
                adaptive=True, drift=True, max_secondary=2, search_all=False):
    """v4.2 inference with fused Fourier reductions on CUDA. CPU keeps the v4.2 path."""
    return _predict(model, lcs, device, batch_size, n_modes, n_boot, adaptive,
                    drift, max_secondary, search_all, fast=True, consensus=True, fused=True)


def _predict(model, lcs, device, batch_size, n_modes, n_boot, adaptive, drift,
             max_secondary, search_all, fast, consensus=False, fused=False):
    if n_modes < 1 or max_secondary < 0 or n_boot < 0 or batch_size < 1:
        raise ValueError("invalid mode, bootstrap or batch count")
    lcs = list(lcs)
    fused = fused and str(device).startswith("cuda") and cuda_available()
    prepared = {} if fused else None
    options = dict(device=device, batch_size=batch_size, n_modes=n_modes,
                   n_boot=n_boot, do_refine=not fast, _prepared=prepared)
    # Binning is independent of the raw detection score. Fill spare slots
    # with binned views on small calls. Trimming still needs the raw score.
    joint = fused and adaptive and 2 * len(lcs) <= batch_size
    proposals = [alternate_view(lc, 0.) for lc in lcs] if joint else []
    binned = {i: v[1] for i, v in enumerate(proposals) if v and v[0] == "binned"}
    results = predict(model, lcs + list(binned.values()), **options)
    trials = dict(zip(binned, results[len(lcs):], strict=True))
    del results[len(lcs):]
    discarded = {}
    views = lcs.copy()
    alternate = {}
    for i, (lc, r) in enumerate(zip(lcs, results)):
        r.update(view="raw", searched_freqs=r["freqs"], raw_period=r["best_period"])
        if adaptive:
            proposal = proposals[i] if joint else alternate_view(lc, r["p_detected"])
            if proposal and (proposal[0] == "binned" or r["p_detected"] < 0.5):
                alternate[i] = proposal
    if alternate:
        pending = [i for i in alternate if i not in trials]
        if pending:
            other = predict(model, [alternate[i][1] for i in pending], **options)
            trials.update(zip(pending, other, strict=True))
        for i, (view, lc) in alternate.items():
            trial = trials[i]
            orig = results[i]
            orig["searched_freqs"] = np.union1d(orig["freqs"], trial["freqs"])
            # Compete as complete posteriors. Summing overlapping candidate
            # probabilities from correlated searches would double count data.
            if trial["modes"] and ((view == "binned" and trial["best_prob"] > orig["best_prob"])
                                   or (view == "trimmed" and trial["p_detected"] > 0.5)):
                views[i] = lc
                if fast:
                    discarded[i] = (lcs[i], orig)
                trial.update(view=view, searched_freqs=orig["searched_freqs"],
                             raw_period=orig["best_period"])
                results[i] = trial
    if fast:
        _finish(results, views, device, n_boot, discarded, prepared=prepared)
    residuals = {}
    for i, (lc, r) in enumerate(zip(views, results)):
        r.update(secondary=[], period_pairs=[], reference_time=float(lc.t.min() + np.ptp(lc.t) / 2))
        if not r["modes"] or r["p_detected"] <= 0.5:
            continue
        m = r["modes"][0]
        fit = update_mode(lc, m, drift, fast=fast, consensus=consensus)
        if fit is None:
            continue
        r.update(best_period=m["period"], best_period_err=m["period_err"])
        r["period_pairs"] = _pairs(lc, r, m, fast=fast)
        multi = sum(r["class_prob"][k] for k in ("RRD", "DSCT", "GDOR"))
        if max_secondary and (search_all or multi > 0.25):
            residuals[i] = replace(lc, y=fit.residual)
    _prewhiten(model, results, residuals, max_secondary, device, batch_size, fast, consensus, fused)
    return results
