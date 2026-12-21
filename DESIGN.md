# NPP — the Neural Posterior Periodogram (research design)

Status: research prototype, not part of `cuperiod`. Developed inside cuPeriod's
`research/neural_periodogram/` and since December 2026 in this standalone repository.

> **Outcome (2026-10-22):** built, trained and validated. See [REPORT.md](REPORT.md).
>
> Changes from the plan below:
> - a fifth channel (32-bin AOV) for detached eclipsing binaries;
> - simulator v2 with the realism fixes found on real data;
> - the final σ rule adds a night-block bootstrap and a time-segment jackknife.
>
> The ablations show the harmonic/alias/window **pair bias** is not needed; attention between
> candidates is.
>
> **Round 2 (2026-10-23):**
> - the pair bias is removed;
> - stage 4 runs on the GPU;
> - ensembles tested: no gain over one well-trained model;
> - validated on OGLE and Gaia;
> - `p_detected = 1 − P(NONE)` replaces P(periodic) as the detection statistic.
>
> See REPORT.md §10.
>
> **Round 3 (2026-10-23):**
> - simulator v3: asymmetric ellipsoidals, an RV Tau period-convention rule (the formal double
>   period only when the alternation is visible), more Gaia-like sparse red-noise and AGN nulls;
> - one production model, `runs/prod_v3/ckpt.pt`: no pair bias, 52k steps from scratch. It matches
>   v2 on all five surveys within the noise and is the most accurate on simulations;
> - ellipsoidal P vs P/2 is a convention to document, not a simulator gap.
>
> See REPORT.md §11.

## The problem with classical periodograms

Every classical periodogram is a fixed test statistic evaluated on a frequency grid:
Lomb-Scargle scores how well a sinusoid fits, PDM/CE score how compact a fold is, and BLS scores a
box. The astronomer then does the real inference by eye:

* "the top peak is P/2 — it's an eclipsing binary, double it";
* "those three peaks are 1 c/d aliases of each other; the fold at the middle one is the cleanest";
* "this peak is at 29.5 d / 1 d / 1 yr — systematics";
* "this red-noise hump isn't a period at all".

Those decisions hinge on the light-curve shape, the harmonic and alias structure of the whole
spectrum, and the sampling window, all at once. No fixed statistic encodes them, which is why
LS halves EB periods and fold methods double pulsator periods. The false-alarm probability is also
miscalibrated as soon as the noise is red or the shape is not a sinusoid.

## Key idea

Learn the expert's judgement and make it a calibrated Bayesian posterior. NPP outputs

* `p(f | D)` — a posterior over frequency (the "neural periodogram"): a mixture of
  modes with probabilities, each with a local width. Example: "P = 0.4123 d (61%) or
  2P = 0.8246 d (38%)", which shows the EB ambiguity instead of hiding it;
* `P(periodic | D)` and the prior-free Bayes factor periodic vs aperiodic;
* a period uncertainty σ_P that is checked for calibration with coverage tests;
* a variable-class posterior for free (multi-task head).

It is trained by simulation-based inference on an on-the-fly simulator, so "calibrated" means
calibrated with respect to an explicit, documented prior over classes, cadences and noise.

## Architecture (four stages)

```
 light curve (≤3 bands, irregular)                      [all on GPU, batched]
   │
   ├─▶ 1. Spectral evidence engine (exact, CUDA kernel)
   │      per trial frequency f on the uniform grid (oversampling 5):
   │        • shared-phase multiband LS (offsets model, VanderPlas & Ivezić 2015)
   │        • per-band 1-harmonic LS, summed over bands
   │        • per-band 3-harmonic LS, summed over bands
   │        • spectral window |W(f)|
   │
   ├─▶ 2. Candidate set (truth-blind, identical in training and inference)
   │      top peaks of each channel → + harmonic family {1/3,1/2,2/3,3/2,2,3}·f
   │      + daily / yearly / measured-window aliases f ± w → snapped to local maxima → K ≤ 64
   │
   ├─▶ 3. Relational candidate transformer
   │      token_k = MLP[ NeuralFold(f_k) ⊕ spectral features(f_k) ]
   │        NeuralFold = circular (phase-shift-invariant) CNN over the multi-band fold binned in
   │        64 phase bins, with the early and late halves of the baseline as separate channels
   │        (their phase drift senses the frequency error, like a phase-locked loop)
   │      attention(i,j) += MLP[ pair relations ]:
   │        log(f_i/f_j), distance to small rationals p/q (harmonics), (f_i−f_j) vs integer c/d
   │        and 1/yr (aliases), and the measured spectral window |W(f_i − f_j)|
   │      + [GLOBAL] token (variability indices, cadence, bands) + [NONE] token
   │      heads: softmax over {candidates, NONE}; P(periodic); Δf and log σ_f per candidate;
   │             variable class
   │
   └─▶ 4. Local refinement + calibrated uncertainty
          per surviving mode: exact multi-band multi-harmonic χ²(f) fit → f̂, σ_f;
          final posterior = Σ_k π_k N(f̂_k, σ_k²) rendered on the grid as the output periodogram
```

Design principles:

* **Exact where physics is exact, learned where judgement is needed.** Precision comes from the
  likelihood; the network makes the discrete decisions (which mode, periodic or not) that
  classical statistics get wrong.
* **Symmetries built in:** invariance to time shifts and magnitude zero points, folds invariant
  to phase shifts, a scale-free description of candidates (f·T, ratios). Harmonic and alias
  relations enter as relative features, so the model generalises across period ranges and
  cadences instead of memorising them.
* **Window-aware:** the alias structure is not hard-coded at 1 c/d. Each light curve's own
  spectral window enters the attention, so it works for Gaia's scanning law, LSST, TESS and
  multi-site networks alike.
* **Multiband native:** three wavelength-sorted band slots with presence masks and λ_eff.
  Missing bands, bands that do not overlap in time (ASAS-SN V→g) and simultaneous bands (Gaia)
  are all just inputs.

Inspiration from audio: this is "pitch detection with a missing fundamental" (CREPE/SPICE
output a pitch posterior plus a voicing confidence) on irregular, multi-band, gappy data, with
the sampling window as a first-class input.

## Simulator (training prior)

Periodic (50%): RRab (± Blazhko), RRc, RRd, classical / type-II Cepheids, RV Tau, HADS/δ Sct
(multi-mode), γ Dor/SPB, Mira (cycle-to-cycle jitter), SR (stochastic damped oscillator, Q 5–50),
spotted rotators (evolving 2-harmonic spot model), EW (contact), EA/EB (physical two-disc eclipse
model with limb darkening, eccentricity, ellipsoidal and reflection), ellipsoidal, generic
non-sinusoidal shapes. Chromatic amplitudes and depths per band.

Aperiodic (50%): constant, DRW (quasar-like), power-law red noise, low-Q oscillators, YSO
dips and bursts, flares, dwarf-nova outbursts, microlensing, transients, trends, and weak
periodic *systematics* at 1 d, 29.5 d and 1 yr, which are labelled aperiodic.

Cadences: ZTF-like (g/r/i), ASAS-SN-like (V then g, multi-site), Gaia-like (G/BP/RP simultaneous,
scanning-law clumps), LSST-like (3 of ugrizy, sparse), OGLE-like (dense I, sparse V), TESS-like
(continuous sectors), random. Noise: heteroscedastic, mis-scaled error bars, outliers (mostly
faint-side), night-correlated jitter, zero-point drifts and steps.

## Validation plan (before anything goes into cuPeriod)

1. Simulated held-out set, per class × cadence × S/N: exact-period recovery, harmonic-aware
   recovery, candidate recall (ceiling), calibration (reliability diagram of mode
   probabilities, ECE), σ coverage (z-scores, 68/95% coverage), ROC/AUC of P(periodic).
2. Real data, blind:
   * ASAS-SN g-band 126 stars (bundled benchmark, VSX periods; single band);
   * SDSS Stripe 82 RR Lyrae, 100 stars (bundled; 3-band subsets of ugriz; sparse);
   * ZTF g/r/i periodic variables across 11 classes (Chen et al. 2020, plus VSX cross-match),
     with quasars and Stripe 82 standard stars as real aperiodic nulls.
3. Baselines: cuPeriod multiband GLS (offsets), per-band multi-harmonic LS, PDM, CE,
   String-Length, and analytic GLS FAP for periodicity detection.

Success criteria: beat the best classical method on exact-period accuracy on real data,
especially EBs (P vs P/2) and sparse multiband data. Mode probabilities calibrated (ECE < 0.05
on held-out sims). σ coverage within ±5% of nominal. P(periodic) AUC above GLS FAP on real
nulls versus real variables.
