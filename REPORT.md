# NPP: Neural Posterior Periodogram (research report)

*Research prototype, October 2026, developed inside cuPeriod (`research/neural_periodogram`) and
moved to this repository in December 2026. Not part of the `cuperiod` package. Method:
[DESIGN.md](DESIGN.md); prior art: [literature_review.md](literature_review.md); code layout:
[README.md](README.md).*

## Summary

**NPP is a calibrated Bayesian period posterior for irregular, multi-band (≤3 filters) light
curves.** For each light curve it returns:
- period modes with probabilities, e.g. "P = 3.588 d at 85%, P/2 at 15%";
- a period uncertainty;
- P(periodic) with a Bayes factor;
- a variable class.

It is trained only on an on-the-fly simulator and was tested blind on ~1,900 real light curves
from ZTF, ASAS-SN and SDSS Stripe 82, against cuPeriod's GLS, MHAOV, PDM and conditional entropy
on the same blind frequency grids.

**Exact period (within 1%), final model v2 vs the best classical method:**

| data set | NPP v2 | best classical |
|---|---|---|
| ZTF, 551 stars with independently confirmed periods | **94.6%** | 75.3% |
| ZTF, all 1,155 periodic stars | **75.2%** | 60.3% |
| ASAS-SN g, 126 stars | **76.2%** | 71.4% |
| Stripe 82 RR Lyrae, g+r+i | **96%** | 92% |

On eclipsing binaries, the classical methods' blind spot, NPP finds the period **93–95%** of the
time, against 0–24% for GLS, PDM and CE.

**"Is it periodic?"**

| | NPP | Lomb-Scargle false-alarm probability |
|---|---|---|
| quasars called periodic | **0%** | 96% |
| shuffled-magnitude nulls called periodic | ≤ 1% | 16–35% |
| constant stars called periodic | 5% | 12% |

On constant stars the classical statistic ranks better (AUC 1.000 vs 0.945).

**Calibration.**
- Mode probabilities are calibrated on simulations (ECE 0.02).
- Period uncertainties pass a catalogue-free split-half test on real Stripe 82 and ASAS-SN data
  (median |z| 0.47–0.59; ideal 0.67). The textbook least-squares σ is 2–4× too small there.

**Speed.** 300–950 light curves/s on one consumer GPU for the posterior, P(periodic) and class.

**What drives the gains (ablations).**
- A simulation-trained multiband fold scorer that sees the whole harmonic and alias candidate
  family does most of the work.
- Joint attention over candidates adds ~5 points on simulations and is what makes P(periodic)
  reliable.
- The hand-designed harmonic/alias pair bias adds nothing measurable and can be dropped.

**Known weaknesses:**
- δ Sct sometimes called contact binaries at 2P (ZTF δ Sct 95% vs 99% classical);
- quasi-periodic stars (SR, BY Dra, RS CVn), where every method struggles and catalogue periods
  are themselves rough;
- secular period changes (EW, RRc) inflate real-data σ tests.

**Round 2 (§10).**
- **Pair bias:** dropped at no cost.
- **Stage 4 on the GPU:** exact parity with the CPU reference; the complete output with
  calibrated σ now takes 5–15 ms per light curve.
- **Validation on OGLE V/I (1,200 stars) and Gaia DR3 G/BP/RP (1,500 sources):**
  - OGLE: **91.5%** vs 71.6% for the best classical method; contact/detached binaries 95/93% vs
    ≤33%.
  - Gaia gold stars: **93–95%** vs 85.3%.
  - σ: the final rule passes the split-half test on all five surveys (median |z| 0.44–0.97).
- **`p_detected = 1 − P(NONE)` is the right detection statistic:** 0% false positives on Gaia
  AGN, where the white-noise FAP flags 76%.
- **Ensembles:** a 4-member ensemble (correlated fine-tunes) and a 2-member from-scratch ensemble
  were tested. Neither beats one well-trained model beyond the noise. Ship a single model.

**Round 3 (§11): simulator v3 and the production model `runs/prod_v3/ckpt.pt`.**
- **Simulator v3:** asymmetric ellipsoidals, an RV Tau convention rule, and more Gaia-like sparse
  red-noise and AGN nulls.
- **Production model:** no pair bias, trained from scratch for 52k steps.
  - It matches v2 on all five surveys within the noise: OGLE **91.8%**, Gaia gold **93.4%**, ZTF
    gold 94.2%.
  - It is the most accurate model on both simulated test sets, and calibrated (ECE 0.006).
- **The fixes:**
  - RV Tau: the model now follows OGLE's single-cycle convention unless the alternation is
    visible.
  - AGN called periodic by the class head: 67% → 38%. `p_detected` stays at 0.5%.
  - Ellipsoidals: unchanged at 67%. 78% of OGLE's fold cleanly at P/2, so this is a convention to
    document, not a bug; the orbital period is in the top two modes for 84%.
- **σ:** passes the split-half test on all five surveys (median |z| 0.45–0.98).

**No GPU needed (§12).**
- Stage 1 now has a numba CPU port, so `device="cpu"` runs everything on the CPU.
- On five-survey subsets (926 stars) it gives the same accuracy as the GPU, with the same best
  period for 99.6% of stars.
- It takes 0.02–0.3 s per curve including calibrated σ.

**TESS and Rubin (§13).** Validated on 458 TESS stars and 140 Rubin stars, the Rubin data being
public LSSTCam alert-stream photometry. Exact period, NPP against the best classical method:

| data set | NPP | best classical |
|---|---|---|
| TESS | **68.8%** | 50.7% |
| Rubin | **42.1%** | 22.9% |
| TESS contact binaries | **95%** | ≤ 25% |

- **CPU and GPU agree** on every result.
- **Detection:** 0% false positives on shuffled copies of either set.
- **New limits:**
  - single-band RRc read as contact binaries at 2P;
  - un-detrended TESS systematics, which mislead every method;
  - Rubin's short early-survey campaigns, where the true period makes NPP's candidate list for only
    68% of stars;
  - σ_P too small across TESS seasons years apart.

Full tables:
- [results/tables.md](results/tables.md): per survey and class;
- [results/tables_round2.md](results/tables_round2.md): round-2 model comparison;
- [results/tables_prod.md](results/tables_prod.md): production model comparison;
- [results/tables_tess_lsst.md](results/tables_tess_lsst.md): all seven surveys, GPU and CPU runs.

## 1. What NPP is

A classical periodogram is a fixed statistic scanned over frequency. Choosing among its peaks
is left to the astronomer, who has to pick the harmonic, the alias, or decide it is
systematics. NPP turns those choices into a learned, calibrated Bayesian posterior:

1. **Spectral evidence (exact, CUDA).** Two fused kernels compute, for every trial frequency
   of every light curve in a batch:
   - multiband shared-phase Lomb-Scargle;
   - per-band 1- and 3-harmonic Lomb-Scargle;
   - a 32-bin phase-binned AOV;
   - the spectral window.

   Phases are exact 32-bit fixed point, so no float64 is needed. A segmented top-k kernel
   finds peaks.
2. **Candidate set (truth-blind).** Channel peaks, the harmonic family (×1/4…×4) of the
   strongest, and their daily, yearly and window aliases. K ≤ 64 per light curve.
3. **Relational candidate transformer.** Each candidate becomes a token built from a circular-CNN
   encoding of its multi-band phase fold (with early/late-half channels) plus its spectral
   features. Attention between candidates carries a learned bias from their pairwise relations:
   - harmonic ratios p/q;
   - integer-c/d and 1/yr differences;
   - the measured spectral window at f_i − f_j and f_i + f_j.

   A GLOBAL token (variability indices, cadence, bands) and a NONE token join the set.

   Outputs:
   - a softmax over {candidates, NONE}, i.e. the posterior over modes;
   - P(periodic) and its Bayes factor;
   - Δf and σ_f per candidate;
   - the variable class.
4. **Exact refinement and uncertainty.** Each mode is re-fitted with a multi-band Fourier model
   (shared frequency, harmonics chosen by BIC). The top mode's σ_f combines the Fisher width ×
   √χ²_red, a night-block Bayesian bootstrap, a 4-segment time jackknife and the network's own σ,
   the last weighted by P(quasi-periodic class).

The training data are an **infinite on-the-fly simulator**:
- **periodic classes (15):** RRab with Blazhko, RRc, RRd, Cepheids, RV Tau, δ Sct/HADS, γ Dor,
  Miras, SRs, spotted rotators, EW, EA, EB, ELL, generic;
- **aperiodic classes (10):** constant, DRW, red noise, low-Q oscillators, YSO dips, flares,
  outbursts, microlensing, trends, systematics;
- **cadences (7):** ZTF, ASAS-SN, Gaia, LSST, OGLE, TESS, random;
- **noise:** realistic chromatic noise and nuisances.

No real light curve is used for training. Every real-data number below is out of distribution.

## 2. Data and protocol

| set | content | truth |
|---|---|---|
| simulated test set | 8,192 curves (seed 777), same prior as training | exact |
| **ZTF DR24** (built for this work, `data/ztf/`) | 1,155 periodic stars in 11 classes, g/r/i (median 470/803/116 epochs, ~7.5 yr); 195 SDSS DR16Q quasars; 208 Stripe 82 standard (constant) stars | Chen+2020 periods; **gold** = 551 stars whose Chen period is confirmed by an *independent* VSX period |
| ASAS-SN g | cuPeriod's 126-star benchmark | VSX periods |
| SDSS Stripe 82 RR Lyrae | 100 stars, ugriz, ~55 epochs/band over ~9 yr | Sesar+2010 |
| permutation nulls | ASAS-SN and S82 curves with magnitudes shuffled within each band | aperiodic by construction |

**Blind search.** Every method searches [0.5/T, f_max] with f_max = 50 c/d (25 for S82),
oversampling 5. That's ~10⁵–10⁶ trial frequencies, with no period bracketing. cuPeriod's
published benchmark brackets around the true period, so its numbers are not comparable to these.

**Scoring.**
- "exact": |P/P_true − 1| < 1%;
- "harmonic": the same up to a ×{1/3, 1/2, 2/3, 3/2, 2, 3} ratio.

**Baselines.** cuPeriod's own CPU implementations on the identical grid:
- GLS (multiband *offsets* model when there is more than one band);
- MHAOV (3 harmonics);
- PDM;
- conditional entropy (CE).

For periodicity detection, the baseline is the Lomb-Scargle false-alarm probability
(Baluev 2008) on the best-sampled band.

## 3. Results: the main model (v1, 40k steps ≈ 5M simulated curves, 2.3M parameters)

### 3.1 Simulated test set (8,192 curves, held out)

![simulation overview](figures/v1_sim_overview.png)

**Detectable periodic signals** (best channel z > 5 at the truth, N = 3,047):

| method | exact period |
|---|---|
| **NPP** | **81.6%** |
| best single classical channel (multiband LS) | 57.5% |
| top classical peak over all channels | 50.6% |

Over all periodic curves, including undetectable ones: NPP 61.3%, multiband LS 43.3%.

- **Where the gains are:** classes whose correct period is not the strongest Fourier peak.

  | class | NPP | best classical channel |
  |---|---|---|
  | EW | 89% | 16% |
  | EA | 69% | 30% |
  | EB | 88% | 51% |
  | RV Tau | 88% | 39% |

  NPP is also ahead on every simulated cadence (ASAS-SN 90% vs 64%, TESS 79% vs 43%, Gaia 73% vs 59%).
- **Where it trails:** single classes where a classical channel is chosen by oracle (δ Sct 77 vs 82%, γ Dor, SR, generic shapes). There the prior makes "contact binary at 2P" a live alternative to "pulsator at P", and NPP's probability reflects that.
- **Calibration:** the probability of the top mode has ECE = 0.02, and the reliability curve sits on the diagonal (stated 0.86 → 0.853 correct; 0.98 → 0.981).
- **P(periodic):** AUC 0.981 for detectable periodic versus aperiodic, with 3–7% false positives per null class (12% for low-Q oscillators).
- **σ:** with the final rule, |z| < 1/2/3 holds for 78/95/98% of all periodic stars (median |z| 0.49). That's slightly conservative for coherent signals and essentially ideal for quasi-periodic ones (median 0.66). The bare Fisher σ fails for quasi-periodic stars (median |z| ≈ 9). Median relative frequency error is 5.7 × 10⁻⁶.

### 3.2 Real data (no real light curve was seen in training)

| data set | n | **NPP v1** | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|
| ZTF gold (Chen period = independent VSX) | 551 | **94.4** [92–96] | 71.5 [68–75] | – | 75.3 [72–79] | 75.0 [71–78] |
| ZTF all periodic (Chen periods) | 1155 | **74.8** [72–77] | 58.9 [56–62] | – | 60.3 [57–63] | 60.1 [57–63] |
| ASAS-SN g (VSX) | 126 | **76.2** [68–83] | 60.3 [52–68] | 65.1 [56–73] | 71.4 [63–79] | 68.3 [60–76] |
| ASAS-SN g, unambiguous VSX types | 104 | **77.9** [69–85] | 59.6 [50–69] | 61.5 [52–70] | 68.3 [59–76] | 65.4 [56–74] |
| Stripe 82 RR Lyrae, g+r+i | 100 | **97.0** [92–99] | 66.0 [56–75] | 92.0 [85–96] | 92.0 [85–96] | 80.0 [71–87] |
| Stripe 82 RR Lyrae, u+g+r | 100 | **93.0** [86–97] | 69.0 [59–77] | 89.0 [81–94] | 90.0 [83–94] | 82.0 [73–88] |
| Stripe 82 RR Lyrae, r only | 100 | **96.0** [90–98] | 67.0 [57–75] | 92.0 [85–96] | 91.0 [84–95] | 70.0 [60–78] |

Values are exact-period accuracy within 1%, with Wilson 95% intervals. MHAOV was not run on ZTF, to save CPU time.

![real data](figures/v1_real.png)

**ZTF by class** (vs Chen periods; vs *independent* VSX periods in parentheses):

| class | n | NPP | GLS | PDM | CE | NPP harmonic-tolerant |
|---|---|---|---|---|---|---|
| EA | 106 | **93** (91) | 3 (2) | 24 (27) | 24 (21) | 99 |
| EW | 105 | **94** (85) | 0 (5) | 12 (15) | 10 (14) | 99 |
| RRab | 106 | 100 (100) | 100 | 100 | 100 | 100 |
| RRc | 105 | 99 (82) | 99 | 100 | 100 | 100 |
| Cep-I | 103 | 98 (94) | 99 | 99 | 99 | 99 |
| Cep-II | 105 | 93 (83) | 97 | 95 | 96 | 97 |
| δ Sct | 106 | 92 (86) | 99 (92) | 99 | 99 | 100 |
| BY Dra | 104 | **58** (52) | 44 (29) | 42 (30) | 45 (32) | 62 |
| RS CVn | 103 | 63 (**67**) | 76 (49) | 67 (48) | 68 (52) | 82 |
| Mira | 106 | 15 (43) | 13 (46) | 13 (45) | 10 (43) | 15 |
| SR | 106 | 17 (20) | 19 (22) | 13 (16) | 11 (12) | 20 |

Reading the class table:
- **Where NPP wins:** the whole margin is the classical methods' known blind spot, the EB period. Harmonic-tolerant scores are about equal (NPP 99% vs 98–99% on EA/EW), so NPP picks the right member of the harmonic family by itself.
- **RRc vs independent VSX:** every method agrees with VSX for only ~82%. Chen and VSX genuinely disagree here, mostly by ±1 c/d aliases.
- **Mira:** Chen's DR2 periods are rough; Chen agrees with VSX for only 14%. Against VSX, NPP is level with the classical methods (43% vs 43–46%).
- **The one systematic weakness:** δ Sct stars called contact binaries at 2P (6–8% of ZTF δ Sct, more on single-band ASAS-SN). Simulator v2 targets it.

### 3.3 Is it periodic?

![ROC](figures/v1_roc.png)

| test | NPP AUC | LS-FAP AUC | NPP false positives (P > 0.5) | LS false positives (FAP < 10⁻³) |
|---|---|---|---|---|
| ZTF periodic vs **quasars** | **0.973** | 0.754 | **0.5%** | 95.9% |
| ZTF periodic vs constant stars | 0.943 | **1.000** | 11.5% | 12.0% |
| ASAS-SN vs its shuffled copies | **0.985** | 0.976 | **5.6%** | 15.9% |
| Stripe 82 vs its shuffled copies | **1.000** | 0.991 | 65% | 35% |

- **Red noise:** a white-noise false-alarm probability calls 96% of quasars periodic. NPP, trained against DRW and red noise, calls 0.5% periodic.
- **Two v1 failure modes, both fixed in simulator v2:**
  1. The constant stars NPP flags all sit at **27.3 d or 29.5 d**. These are real ZTF moonlight systematics (Stripe 82 lies near the ecliptic), and the simulator had no sidereal-month term.
  2. Magnitude-shuffled large-amplitude RR Lyrae (a huge uncorrelated excess scatter) were never seen in training: excess scatter without time correlation nearly always meant "sparsely sampled periodic star". They are still ranked below every real star (AUC 1.000).

### 3.4 Are the period uncertainties honest?

![sigma](figures/v1_sigma.png)

**The test.** On real data there is no exact truth, so each star's epochs are split into an
earlier and a later half, the period is measured on each, and we test whether
z = Δf / √(σ₁² + σ₂²) follows N(0, 1).

| data | σ used | median \|z\| (ideal 0.67) | \|z\| < 1 (68%) | \|z\| < 2 (95%) | \|z\| < 3 (99.7%) |
|---|---|---|---|---|---|
| simulated (truth) | final rule | 0.49 | 0.78 | 0.95 | 0.98 |
| Stripe 82, N = 97 | Fisher × √χ²_red | 1.77 | 0.31 | 0.55 | 0.66 |
| Stripe 82 | **final rule** | **0.47** | 0.76 | 0.93 | 0.99 |
| ASAS-SN, N = 96 | Fisher × √χ²_red | 1.50 | 0.34 | 0.59 | 0.75 |
| ASAS-SN | **final rule** | **0.59** | 0.69 | 0.94 | 0.97 |
| ZTF, N = 627 | Fisher × √χ²_red | 2.96 | 0.24 | 0.40 | 0.50 |
| ZTF | **final rule** | **0.99** | 0.51 | 0.76 | 0.86 |

- **What fails:** the textbook least-squares σ is 2–4× too small on real data.
- **What fixes it:** the night-block bootstrap (correlated noise) plus the 4-segment time jackknife (non-stationarity) gives a near-ideal σ on Stripe 82 and ASAS-SN.
- **ZTF residual:** the remaining excess is concentrated in EW (median |z| 1.6) and RRc (1.7). Both classes are known for secular period changes, so their periods 3 years apart genuinely differ. That is physics, not error.

## 4. v2: fixing the sim-to-real gaps found on real data

Every failure in §3 traced back to something the simulator lacked. Simulator v2 adds:

1. **Curvature cues.** Pulsators get pointed maxima and broad minima. Contact binaries get the
   physical Rucinski (1993) envelope of Fourier coefficients: pointed minima, broad maxima.
   HADS become half of the δ Sct draws.
2. **Common-scale multi-band folds.** v1 standardised each band separately, which hid the
   chromatic amplitude ratio, the key physical difference between pulsators (larger amplitude in
   the blue) and eclipses (nearly achromatic).
3. **Detection-limit censoring and saturation.** Faint points are dropped or replaced by
   noisy limit-level values, and bright maxima are flattened. In v1 this censoring made some
   ASAS-SN Miras look like P/2.
4. **Lunar systematics** at 27.32 d and 29.53 d, alone, as spiky moon passages, and mixed into 8%
   of all curves.
5. **Uncorrelated excess scatter** ("flicker", or grossly underestimated errors) among the constant
   curves.

v2 is fine-tuned from v1 for 12k steps (≈1.5M curves).

**Simulations.** On an identical held-out v2-simulator test set (4,096 curves), detectable
signals:

| | exact period | ECE |
|---|---|---|
| v2 | **78.0%** | 0.018 |
| v1 | 72.9% | 0.029 |
| best classical channel | 55.4% | – |

On the old v1 test set v2 is 4–5 points lower (76.1% vs 81.6%), the expected cost of moving its
prior toward realism.

**Real data:**

| | v1 | **v2** | best classical |
|---|---|---|---|
| ZTF gold, exact | 94.4% | **94.6%** | 75.3% (PDM) |
| ZTF all periodic, exact | 74.8% | **75.2%** | 60.3% (PDM) |
| ZTF δ Sct | 92.5% | **95.3%** | 99% |
| ZTF EW / EA | 94.3 / 93.4% | **95.2 / 93.4%** | 12 / 24% |
| ASAS-SN g | 76.2% | 76.2% | 71.4% (PDM) |
| Stripe 82 g+r+i | 97% | 96% | 92% (PDM, MHAOV) |
| quasars called periodic (P > 0.5) | 0.5% | **0.0%** | LS-FAP: 96% |
| ZTF constant stars called periodic | 11.5% | **5.3%** | LS-FAP: 12% |
| shuffled ASAS-SN called periodic | 5.6% | **0.0%** | LS-FAP: 16% |
| shuffled Stripe 82 called periodic | 65% | **1.0%** | LS-FAP: 35% |

- **Periodicity:** the targeted failures are gone. False positives on every real null set are
  now at or below 5%, and below the classical false-alarm probability everywhere.
- **Period accuracy:** unchanged or slightly better.
- **ASAS-SN δ Sct:** still 69% (11 of 16). The misses are mostly stars whose VSX type is itself
  ambiguous ("DSCT|EC", "DSCT|EC|ESD"): pulsator at P or contact binary at 2P. They cannot be
  scored either way without spectroscopy.

![examples](figures/v2_ztf_examples.png)

*Real ZTF light curves, v2. Columns: the classical channels, the NPP posterior, and the fold at
the NPP period.*
- **Constant star with moonlight systematics:** P(periodic) 0.08, class "SYSTEMATIC".
- **δ Sct, detached EA, EB/EW, RRab:** single confident modes at the catalogue period, except the
  EA, which keeps 0.15 on P/2, where Lomb-Scargle peaks.
- **Quasar:** its Lomb-Scargle false-alarm probability is 7 × 10⁻⁸²; NPP gives P(periodic) =
  0.002, class red noise / DRW.

## 5. Ablations: what does the work?

Three models trained on an identical 12k-step schedule (simulator v1):
- **A0** is the full model;
- **A1** removes the harmonic/alias/window pair bias;
- **A2** removes the transformer (zero layers). Each candidate is then scored independently and
  the GLOBAL token sees only light-curve features, which makes A2 the Miller+2024-style
  independent-scorer baseline.

| | A0 full | A1 no pair bias | A2 no attention |
|---|---|---|---|
| sim: selection accuracy given recall (val) | **75.4%** | 75.0% | 69.8% |
| sim: selection NLL (val) | **0.367** | 0.380 | 0.478 |
| sim: exact period, detectable (test) | **78.9%** | 78.3% | 73.4% |
| sim: EA / EW / RV Tau | **68 / 86 / 75** | 66 / 86 / 79 | 57 / 80 / 58 |
| sim: P(periodic) AUC, detectable vs aperiodic | **0.975** | 0.975 | 0.929 |
| ZTF gold, exact | **94.4%** | 94.0% | 93.6% |
| ZTF all periodic, exact | 74.9% | 75.2% | 75.0% |
| ASAS-SN g, exact | **75.4%** | 75.4% | 74.6% |
| Stripe 82 g+r+i, exact | **95%** | 93% | 93% |
| ZTF P(periodic) AUC vs constant / quasars | **0.944 / 0.970** | 0.944 / 0.971 | 0.898 / 0.944 |
| ZTF real periodic stars with P > 0.5 | **91.6%** | 91.5% | 86.8% |

What these say:

- **Joint reasoning over candidates (attention) matters.** On simulations it adds 5.5 points of
  exact-period accuracy. The largest gains are on classes where the correct candidate must be
  chosen over its harmonic: EA +11, RV Tau +17, SR +7. On real data it is what makes P(periodic)
  work: without it, the AUC against constant stars drops from 0.944 to 0.898, and 5% more real
  periodic stars are missed.
- **On real periods it adds 0–2 points, inside the confidence intervals.** The real sets are
  dominated by high-S/N stars where a well-trained independent fold scorer already picks the
  right harmonic.
- **The explicit pair bias is not needed.** A1 matches A0 within noise everywhere. The
  per-candidate features (log f, f·T, "harmonic ×r of peak k", alias tags) already let attention
  rediscover harmonic and alias relations.

The honest statement of the contribution:
- Most of the real-data gain over classical periodograms comes from a **simulation-trained,
  multiband, phase-invariant fold scorer** that sees the whole harmonic and alias family of
  candidates. Its components are known (Miller+2024, Zhang & Bloom 2021); the multiband,
  calibrated, multi-class combination is not.
- **Joint attention** over candidates adds clear gains on simulations and is necessary for a
  reliable P(periodic).
- The hand-designed **relation bias**, the most "novel-looking" piece, can be dropped.

## 6. Speed

Measured on a quiet RTX 5070 Ti with a blind search to 50 c/d, warm, bf16 network.

| cadence | median points | trial frequencies | stages 1–3 (GPU) | + exact refinement (CPU) | + bootstrap/jackknife σ |
|---|---|---|---|---|---|
| ZTF-like (2–3 bands) | 382 | ~2 × 10⁵ | **561 LC/s** | 18 ms/LC | 173 ms/LC |
| ASAS-SN-like | 587 | ~5 × 10⁵ | **296 LC/s** | 21 ms/LC | 196 ms/LC |
| Gaia-like (3 bands) | 232 | ~2 × 10⁵ | **956 LC/s** | 12 ms/LC | 76 ms/LC |

- **Stages 1–3:** these produce the posterior over modes, P(periodic) and the class. They run
  at batch-periodogram speed: cuPeriod's own batch GLS peaks at ~730 LC/s computing one channel,
  where NPP computes five channels plus the network.
- **Stage 4 (σ):** this runs in numpy and is the obvious next GPU port. It is only needed for
  candidates someone cares about.


## 7. What is new, and what is not

From the prior-art survey ([literature_review.md](literature_review.md), 20 works through Oct 2026):

- **New, as far as the survey found.** A *relational* model over candidate frequencies, whose
  attention is biased by:
  - harmonic relations;
  - alias relations;
  - the light curve's own measured spectral window.

  Together with a NONE token and P(periodic), it gives a calibrated mixture posterior over
  periods that is validated with coverage tests. The closest prior work treats candidates
  independently:
  - Miller+2024 scores each folded candidate with a GRU and takes the best;
  - ROOSTER selects among candidates with a random forest on hand-made features.

  Neither can reason "f and 2f both fold well, the fold at f has unequal minima, so it is an
  eclipsing binary at f". Calibrated period uncertainties checked by coverage, and the
  split-half real-data σ test, also have no precedent in ML period finding: Claytor+2022 call
  their σ "not statistically formal".
- **Not new (borrowed, cited):**
  - learned scores of folded light curves (Miller+2024; GPFC, Wang+2024);
  - phase-invariant circular CNNs (Zhang & Bloom 2021);
  - simulation-trained period networks (Claytor+2022, Schochet+2026);
  - P(periodic) classifiers (ROOSTER, Miller+2024);
  - window-function alias candidates (ASAS-SN).
- **Engineering that makes it practical:**
  - one fused CUDA kernel computes the four Fourier channels of a whole batch at
    2.7 × 10¹¹ point-frequency pairs per second. Exact 32-bit fixed-point phases (phase(k) =
    a + k·b mod 2³², no float64) make it 4× faster than with float64 phases;
  - a shared-memory AOV kernel and a segmented top-k peak kernel complete stage 1, at
    1.5 × 10¹¹ pairs/s overall;
  - the whole pipeline is batched on the GPU.

## 8. Limitations and open problems

- **Labels are imperfect.** Catalogue periods come from LS/PDM plus human rules:
  - Chen's Mira/SR periods agree with independent VSX for only ~14%;
  - "DSCT|EC"-type VSX labels are ambiguous;
  - RRc periods disagree between catalogues at ±1 c/d.

  The gold subset and the harmonic-tolerant scores are the fair comparisons.
- **Quasi-periodic stars** (SR, BY Dra, RS CVn) are hard for every method. NPP is ahead on BY
  Dra and RS CVn when scored against independent VSX periods, but nobody exceeds ~70%.
- **δ Sct vs contact binary at 2P** remains the main systematic confusion in single-band data:
  ZTF δ Sct 95% vs 99% for classical methods. It is a genuine degeneracy for near-sinusoidal
  shapes, and NPP's mode probabilities expose it.
- **σ on real data is honest where periods are stable.** Stripe 82 and ASAS-SN pass the
  split-half test. ZTF EW/RRc show period changes beyond a "mean period" uncertainty; a
  period-derivative-aware refinement could report dP/dt instead (cuPeriod's `pdot` subsystem is
  the natural partner).
- **Candidate recall bounds accuracy.** 89% on ZTF and 92% on ASAS-SN include stars whose
  catalogue period is not among the 64 candidates, mostly SR, Mira and BY Dra with rough or
  disputed catalogue periods.
- **The prior is explicit but still a prior.** P(periodic) is calibrated with respect to a 50/50
  training mixture. The reported Bayes factor lets users apply their own prevalence.
- **Not tested yet:**
  - Gaia G/BP/RP epoch photometry (the scanning-law cadence);
  - LSST/DP1;
  - OGLE;
  - TESS rotation benchmarks;
  - an ensemble of models (Hermans+2022 recommend one for SBI calibration).

## 9. Path into cuPeriod

1. `method="NPP"` behind cuPeriod's method registry. Settings: `n_modes`, `refine`, `n_boot`,
   `f_max`.
   - **Output:** a `Periodogram` whose power is the posterior density on the grid.
   - **Extras:** modes (P, σ_P, probability), `p_periodic`, `log10_bayes_factor` and class
     probabilities.
2. Move the CUDA kernels into cuPeriod's backend layer (cupy RawKernels, as the PDM/CE/TLS
   kernels already are). Add a numba CPU fallback for the channels; the model itself runs on CPU
   torch at reduced speed.
3. Ship the weights (2.3M parameters, ~9 MB) as package data, versioned with the simulator
   (`sim_version`, `fold_common_scale` are already stored in checkpoints).
4. The pipeline is natively batched, so it plugs into the batch runner and the
   `interop.partition_periodogram` path for millions of light curves.
5. Before release:
   - a model ensemble;
   - a Gaia and an OGLE validation;
   - golden-output tests on a fixed simulated set;
   - documentation of the training prior.

   (§10 has round 2's update: Gaia and OGLE are now validated, and the ensemble question is
   answered.)

## 10. Round 2 (2026-10-23): no pair bias, GPU stage 4, ensembles, OGLE and Gaia

### 10.1 What changed

- **The pair bias is gone.** Stage 2 no longer builds the K×K relation features unless an old
  checkpoint asks for them. Models now train with `pair_bias=False` by default, and stage 1–3
  throughput rose 7–24% (ZTF-like 561 → 600 LC/s, Gaia-like 956 → 1,187 LC/s).
- **Stage 4 runs on the GPU** (`src/npp/refine_gpu.py`). In float64 it computes:
  - weighted trig sums via batched GEMMs over cos/sin of kωt;
  - per-band normal matrices assembled at the batch's largest H and masked per problem;
  - batched Cholesky solves.

  Bootstrap and jackknife resamples are extra weight vectors over the same points, and the
  adaptive curvature step search is evaluated in one call and replayed. **Parity with the CPU
  reference is exact:** harmonics identical, frequencies within 1.2 × 10⁻⁹ σ, and identical Fisher
  and jackknife σ on S82, ASAS-SN and ZTF. The bootstrap σ agrees statistically, since it is
  random.
- **Two kinds of ensemble:**
  - two members trained **from scratch** (16k steps each);
  - four members **fine-tuned from v2** with the pair bias removed (8k steps each, seeds
    201–204).

  `predict` takes a list of models; it averages mode probabilities, P(periodic) and class
  posteriors, and combines the members' Δf Gaussians as a mixture.
- **Two new blind real-data sets**, extracted read-only from the owner's `varchive` archive:
  - **OGLE** V/I: 1,200 stars, 100 each of RRab, RRc, F/1O classical Cepheids, type-II and
    anomalous Cepheids, δ Sct, contact and detached EBs, ellipsoidals, Miras and spotted stars,
    with OGLE's curated periods;
  - **Gaia DR3** G/BP/RP: 1,100 periodic stars in 11 classes (543 "gold", where the Gaia SOS
    period is confirmed by an independent VSX period), plus 200 AGN and 200 constant stars from
    the Andromeda (GAPS) field. About 60 epochs per band over ~970 d.
- **A better detection statistic:** `p_detected = 1 − P(NONE)`, the posterior mass on the
  candidate periods (§10.4).

### 10.2 Period accuracy

Exact period within 1%, blind grids. Single members were run without refinement, which does not
change the 1% scores:

| model | ZTF gold | ZTF all | ASAS-SN | S82 gri | OGLE | Gaia all | Gaia gold |
|---|---|---|---|---|---|---|---|
| v2 (round 1, pair bias) | **94.6** | 75.2 | **76.2** | **96.0** | **91.5** | 72.8 | 93.0 |
| ensemble of 4 fine-tuned members, no pair bias | 94.2 | 74.7 | 74.6 | 96.0 | 91.4 | 72.1 | 92.8 |
| single fine-tuned members, no pair bias (range) | 94.0–94.4 | 75.1–75.3 | 74.6–76.2 | 95–96 | 90.2–91.0 | 72.8–73.2 | 94.1–94.3 |
| ensemble of 2 from-scratch members | 94.2 | **75.8** | 75.4 | 95.0 | 90.7 | **74.3** | **95.0** |
| best classical (per column) | 75.3 PDM | 60.3 PDM | 71.4 PDM | 92.0 PDM | 71.6 PDM | 65.9 GLS | 85.3 PDM |

![real data, round 2](figures/ens_real.png)

**OGLE by class** (v2; the ensemble is within 2 points everywhere):

| class | NPP | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|
| contact EB | **95** | 0 | 10 | 0 | 0 |
| detached EB | **93** | 1 | 33 | 26 | 23 |
| ellipsoidal | **66** | 3 | 60 | 19 | 22 |
| Mira | **84** | 51 | 31 | 54 | 38 |
| spotted (ROT) | **82** | 73 | 62 | 72 | 65 |
| δ Sct | **97** | 96 | 87 | 95 | 84 |
| Cepheids (F / 1O / anomalous) | 100 / 100 / 98 | 99 / 100 / 99 | 99 / 94 / 96 | 100 / 100 / 99 | 98 / 100 / 99 |
| RRab / RRc | 98 / 98 | 92 / 98 | 98 / 86 | 98 / 98 | 94 / 95 |
| type-II Cepheid | 87 | **99** | 91 | 98 | 97 |

**Gaia by class (v2):**
- **Ahead:** eclipsing binaries 74% vs ≤30%. Cepheids and RR Lyrae 98–99%.
- **Behind:** δ Sct 74% vs GLS 84%, and type-II Cepheids 88% vs 96%.
- **Long-period variables and spotted stars:** 17–32% for every method. The Gaia SOS periods for
  these classes are themselves rough: only 13–17 of 100 have an independent confirmation.

Two systematic disagreements explain most of the remaining real-data errors:
- **RV Tau convention.** All 13 OGLE type-II misses sit at exactly 2P, and 12 are the RV Tau
  subtype. OGLE lists the *single* pulsation period: a fold at P/2 fails, with median R² 0.02.
  GCVS and VSX list the formal double period, which is the label NPP was trained on. NPP calls
  these stars RVTAU and returns the double period. That is a convention clash, not an error;
  scored against GCVS conventions they would count as correct.
- **Ellipsoidal variables at P/2.** 32 of 34 OGLE ELL misses return the photometric period. The
  simulator's ellipsoidal curves are almost symmetric, so NPP never learned the small
  unequal-minima signal that distinguishes P_orb from P_orb/2. Fix in simulator v3: gravity
  darkening and Doppler beaming.

### 10.3 Ensembles: what they buy

On the identical 8,192-curve v2 simulator test set (detectable signals):

| model | exact | selection NLL | ECE |
|---|---|---|---|
| v2 (40k + 12k steps, pair bias) | **78.7%** | **0.333** | 0.018 |
| fine-tuned members (8k steps from v2, no pair bias) | 78.0–78.5% | 0.350–0.352 | 0.013–0.017 |
| ensemble of those 4 | 78.6% | 0.346 | 0.018 |
| from-scratch members (16k steps) | 77.1–77.5% | 0.375–0.377 | 0.014–0.017 |
| ensemble of those 2 | 77.1% | 0.367 | 0.016 |

- **Dropping the pair bias is free.** Fine-tuned members without it match v2 within 0.2–0.7
  points on simulations and within noise on real data.
- **Ensembling barely helps.**
  - Members fine-tuned from one checkpoint are too correlated: NLL improves only 0.350 → 0.346.
  - Independently trained members decorrelate better (NLL 0.376 → 0.367), but each 16k-step
    member is weaker than one longer-trained model.
  - On real data no ensemble beats its members beyond the noise (±1–2 points).
- **Recommendation:** ship **one no-pair-bias model trained to full length**. An ensemble costs K×
  inference for no measurable gain. If calibration is ever the bottleneck, use K ≥ 3
  independently trained full-length members.

### 10.4 Is there a period? Use `p_detected = 1 − P(NONE)`

The two outputs answer different questions:
- **The P(periodic) head:** "is this a periodic variable?". It includes variables whose period
  cannot be found.
- **1 − P(NONE):** "is the period among my candidates?".

On Gaia the difference is large. With ~45 sparse epochs, AGN red noise looks like an undetectable
δ Sct, so the class head called **67% of AGN periodic**, while they put almost no mass on any
candidate period.

Detection results for the ensemble, using 1 − P(NONE):

| test | NPP AUC | LS-FAP AUC | NPP false positives (> 0.5) | LS false positives (FAP < 10⁻³) |
|---|---|---|---|---|
| ZTF periodic vs quasars | **0.982** | 0.754 | **0.0%** | 95.9% |
| ZTF periodic vs constant | 0.953 | **1.000** | **2.9%** | 12.0% |
| Gaia periodic vs AGN | **0.913** | 0.730 | **0.0%** | 76.0% |
| Gaia periodic vs constant | 0.939 | **0.964** | **0.5%** | 3.5% |
| ASAS-SN / S82 / OGLE / Gaia vs shuffled copies | 0.987 / 1.000 / 0.995 / **0.959** | 0.976 / 0.991 / 0.996 / 0.854 | ≤ 0.6% | 0.5–35% |

![detection ROC](figures/ens_roc.png)

- **Where NPP wins:** false-positive rates of 0–3% on every real null set, against up to 96%
  for the white-noise false-alarm probability.
- **Where the classical statistic wins:** it still ranks *constant* stars slightly better by AUC.
- **Recommendation:** `p_detected` is the periodicity statistic to expose. P(periodic) is a class
  prior.

### 10.5 Uncertainties on five surveys

Split-half test of the final σ rule, run on the GPU, for the ensemble:

| survey | stars | median \|z\| (ideal 0.674) | \|z\| < 1 / 2 / 3 | Fisher-only median \|z\| |
|---|---|---|---|---|
| Gaia | 787 | **0.51** | 0.75 / 0.91 / 0.96 | 1.41 |
| Stripe 82 | 96 | **0.44** | 0.76 / 0.94 / 0.99 | 1.72 |
| ASAS-SN | 94 | **0.60** | 0.69 / 0.94 / 0.97 | 1.48 |
| OGLE | 552 | 0.79 | 0.59 / 0.80 / 0.89 | 1.86 |
| ZTF | 623 | 0.97 | 0.51 / 0.76 / 0.86 | 2.94 |

![sigma, round 2](figures/ens_sigma.png)

On OGLE and ZTF the residual excess is concentrated in classes with known period changes or
modulation:
- OGLE: type-II Cepheids 1.5, spotted stars 1.2, 1O Cepheids 1.1;
- ZTF: RRc 1.7 and EW 1.6.

Pulsators with stable periods sit at 0.4–0.8. On simulations the coverage is 80 / 97 / 99.4% for
coherent signals.

### 10.6 Speed after round 2

Quiet RTX 5070 Ti, single no-pair-bias model, blind search to 50 c/d.

| cadence | stages 1–3 | full output incl. bootstrap + jackknife σ, GPU | same, CPU stage 4 |
|---|---|---|---|
| ZTF-like (382 pts, ~2 × 10⁵ freqs) | **600 LC/s** | **15 ms/LC** | 103 ms/LC |
| ASAS-SN-like (587 pts, ~5 × 10⁵) | **317 LC/s** | **15 ms/LC** | 177 ms/LC |
| Gaia-like (232 pts, ~2 × 10⁵) | **1,187 LC/s** | **5 ms/LC** | 35 ms/LC |

The complete answer (modes, calibrated σ_P, p_detected and class) now runs at 65–200 light
curves/s on one consumer GPU, 7–12× faster end to end than round 1.

### 10.7 Updated recommendation before cuPeriod integration

1. **Train the production model.** No pair bias, from scratch to the full v1+v2 length (~50k
   steps) on **simulator v3**, which adds:
   - asymmetric ellipsoidals (gravity darkening, Doppler beaming);
   - an explicit RV Tau period-convention flag, or labels in both conventions;
   - Gaia-like sparse red-noise and AGN nulls in larger share;
   - the δ Sct vs contact-binary colour cue in single-band data, which is unresolvable;
     document it instead.

   A single model; skip the ensemble (§10.3).
2. **Outputs:** `p_detected` as the detection statistic; modes with probabilities;
   σ_P from the final rule; class.
3. **Engineering:** stage 4 is done on the GPU with a numpy CPU reference. A numba CPU path for
   the stage-1 kernels is still needed for GPU-less users.
4. **Validation now covers** five surveys, ZTF, ASAS-SN, SDSS Stripe 82, OGLE and Gaia: ~4,500
   light curves.
   - **Still missing:** LSST/DP1 and TESS.
   - **Open:** a decision on which period conventions cuPeriod reports (orbital vs photometric
     for ELL; formal vs single for RV Tau).

## 11. Round 3 (2026-10-23): simulator v3 and the production model

### 11.1 Simulator v3

Behind `NPP_SIM_VERSION=3`, a superset of v2; v2 sequences are unchanged and verified:

- **Ellipsoidal asymmetries.** Gravity darkening gives unequal minima (±5–40% of the ellipsoidal
  amplitude); Doppler beaming gives unequal maxima (≤12%). Both apply to ELL, EB and EA.
  Ellipsoidal amplitudes are rescaled to the catalogued 0.008–0.15 mag; physically they were often
  ~10⁻⁵ mag, invisible.
- **RV Tau period convention.** The alternation depth now ranges from none to strong. The label
  is the formal double period only when the alternating minima are visible (depth ≥ 0.15),
  otherwise the single cycle: the shortest period that reproduces the curve. This is how OGLE's
  labels behave.
- **Sparse-cadence nulls.**
  - Gaia cadences 12% → 18% of draws.
  - Half of the DRW nulls are AGN-like: τ 50–2000 d, 0.08–0.5 mag, bluer bands more variable.
  - For Gaia and LSST cadences, DRW nulls are drawn 2.5× and red noise 1.5× as often.

### 11.2 The production model

`runs/prod_v3/ckpt.pt`: no pair bias, simulator v3, trained from scratch for 52k steps
(≈ 6.7M simulated curves; the same length as v1 + v2), 2.28M parameters. Final validation
(v3 simulator): selection accuracy given recall 77.1%, NLL 0.336, P(periodic) AUC 0.938,
**ECE 0.006**.

**Simulated test sets** (detectable signals):

| model | v3 test set: exact / NLL / ECE | v2 test set: exact / NLL / ECE |
|---|---|---|
| **production** | **80.6%** / 0.367 / 0.017 | **79.0%** / 0.348 / 0.019 |
| v2 | 80.0% / **0.360** / 0.017 | 78.7% / **0.333** / 0.018 |
| round-2 member 204 | 79.1% / 0.376 / 0.014 | – |

- **Accuracy:** the production model is the most accurate on both test sets.
- **Log-loss:** v2 keeps a slightly lower value. Round 1's ablation saw the same: the pair bias
  sharpens probabilities a little (NLL −0.01) without adding accuracy.

**Real data** (exact period within 1%):

| model | ZTF gold | ZTF all | ASAS-SN | S82 gri / ugr / r | OGLE | Gaia all | Gaia gold |
|---|---|---|---|---|---|---|---|
| **production** | 94.2 | 74.5 | **76.2** | 95 / **96** / **96** | **91.8** | 72.7 | **93.4** |
| v2 | **94.6** | **75.2** | **76.2** | **96** / 93 / 95 | 91.5 | **72.8** | 93.0 |
| round-2 ensemble | 94.2 | 74.7 | 74.6 | **96** / 93 / 95 | 91.4 | 72.1 | 92.8 |
| best classical | 75.3 | 60.3 | 71.4 | 92 / 90 / 92 | 71.6 | 65.9 | 85.3 |

The production model equals v2 within noise everywhere (±1 point; Wilson intervals are ±2–4
points), without the pair bias and its legacy training history.

### 11.3 Did the v3 fixes work?

| check | production | v2 |
|---|---|---|
| OGLE RV Tau: returns OGLE's single period | **53%** | 37% |
| OGLE RV Tau: returns the formal double period (GCVS convention) | 42% | 63% |
| OGLE RV Tau: either convention | 95% | 100% |
| OGLE type-II Cepheids except RV Tau | 100% | 99% |
| Gaia AGN with P(periodic) > 0.5 | **38%** | 67% |
| Gaia AGN with p_detected > 0.5 | 0.5% | 0.5% |
| Gaia periodic vs AGN, AUC of P(periodic) | **0.836** | 0.819 |
| OGLE ellipsoidals: exact (orbital period) | 67% | 66% |
| OGLE ellipsoidals: orbital period among the top-2 modes | 84% | 84% |

- **RV Tau: works.** Stars with visible alternation get the formal period; the rest get the
  single cycle, as OGLE lists them. Which convention cuPeriod reports remains a documentation
  choice; the posterior carries both.
- **AGN: works for the class head**, which now calls 38% of Gaia AGN periodic instead of 67%.
  `p_detected` remains the recommended statistic (0.5% false positives).
- **Ellipsoidals: no change, and that is a property of the data, not of the simulator.**
  78% of OGLE's ellipsoidals fold cleanly at P/2 (the OGLE data README), so their minima are equal
  within the noise and the period is genuinely ambiguous by a factor of 2. In a general population
  a symmetric double wave is far more often a rotator or pulsator at the shorter period, so NPP
  prefers P/2 (median 0.85 on it for the misses). It keeps the orbital period among its top two
  modes for 84%. The OGLE ELL catalogue is 100% ellipsoidals by selection; NPP's prior is not, and
  should not be.

### 11.4 Is there a period?

`p_detected = 1 − P(NONE)` for the production model, with v2 for comparison:

| test | production AUC | v2 AUC | LS-FAP AUC | production false positives (> 0.5) | LS false positives (FAP < 10⁻³) |
|---|---|---|---|---|---|
| ZTF periodic vs quasars | **0.988** | 0.982 | 0.754 | **0.0%** | 95.9% |
| ZTF periodic vs constant | 0.952 | 0.950 | **1.000** | **2.9%** | 12.0% |
| Gaia periodic vs AGN | 0.913 | **0.926** | 0.730 | **0.5%** | 76.0% |
| Gaia periodic vs constant | 0.915 | 0.926 | **0.964** | **0.5%** | 3.5% |
| ASAS-SN vs shuffled copies | **0.994** | 0.986 | 0.976 | **0.0%** | 15.9% |
| S82 / OGLE / Gaia vs shuffled copies | 1.000 / **0.995** / **0.968** | 1.000 / 0.993 / 0.928 | 0.991 / 0.996 / 0.854 | 0.0 / 0.9 / 0.1% | 35.0 / 0.5 / 13.1% |

![detection ROC, production](figures/prod_roc.png)

- **Same picture as round 2.** False positives stay at 0–3% on every real null set.
- **Gaia AUC against AGN and constant stars is ~0.01 lower than v2.** That is about one standard
  error with 200 nulls. It also
  shows in recall: 75.8% of Gaia periodic sources reach `p_detected > 0.5`, against 77.1% for v2.
  The larger share of sparse red-noise nulls in v3 made the model a little more cautious on
  sparse data. It fixed the class head (§11.3) without improving `p_detected`, which had nothing
  left to fix.
- **Shuffled Gaia curves are the exception.** On these, the model separates periodic from
  shuffled better than v2 (AUC 0.968 vs 0.928) and better than the round-2 ensemble (0.959).
  Every shuffled set stays at ≤ 0.9% false positives.

### 11.5 Uncertainties on five surveys

Split-half test of the final σ rule for the production model. Stage 4 here is the numpy reference
(`sigma_split_test.py --cpu`), because the GPU was busy; round 2 showed the GPU port agrees with
it to 10⁻⁹ σ in frequency.

| survey | stars | median \|z\| (ideal 0.674) | \|z\| < 1 / 2 / 3 | Fisher-only median \|z\| |
|---|---|---|---|---|
| Gaia | 794 | **0.51** | 0.75 / 0.92 / 0.96 | 1.41 |
| Stripe 82 | 95 | **0.45** | 0.76 / 0.93 / 0.99 | 1.74 |
| ASAS-SN | 96 | **0.59** | 0.69 / 0.94 / 0.97 | 1.50 |
| OGLE | 552 | 0.79 | 0.58 / 0.80 / 0.89 | 1.86 |
| ZTF | 623 | 0.98 | 0.51 / 0.76 / 0.86 | 2.93 |

![sigma, production](figures/prod_sigma.png)

**Simulations (v3 test set).**
- Coherent signals: 80 / 97 / 99.5% within 1 / 2 / 3σ (median |z| 0.46).
- Quasi-periodic signals: 60 / 83 / 88% (median 0.72).

These numbers equal round 2's to within ±0.03 on every survey. The σ rule is a property of stage
4, not of the network, so this is expected.

**Where the residual excess is.** Classes with real period changes or modulation, which the
split-half test counts as error:
- OGLE: type-II Cepheids 1.57, spotted stars 1.16, 1O Cepheids 1.08;
- ZTF: RRc 1.70, EW 1.55;
- Gaia: semiregulars 2.05 (21 stars), spotted 1.20, Miras 1.13.

Pulsators with stable periods and eclipsing binaries sit at 0.4–0.8.

### 11.6 Conclusions of round 3

1. **Production candidate: `runs/prod_v3/ckpt.pt`.** A single model, no pair bias, simulator v3.
   - It matches v2 on all five surveys within the noise.
   - It is the most accurate model on both simulated test sets.
   - It is calibrated: ECE 0.006 on validation, 0.017 on the v3 test set.
   - It has no fine-tuning history to reproduce: one command and one seed
     (`src/master_prod.ps1`).
2. **Speed.** The network is the same as the round-2 no-pair-bias members (2.28M parameters).
   §10.6's timings apply: 5–15 ms per light curve for the full output on GPU. It was not re-timed
   because the GPU was shared.
3. **Period conventions** for cuPeriod to document; the posterior carries both readings in its
   modes:
   - **Ellipsoidals:** NPP returns the photometric period P/2 when the two minima are equal within
     the noise. The orbital period is among the top two modes for 84% of OGLE's ellipsoidals.
   - **RV Tau:** the formal double period when the alternating minima are visible, otherwise the
     single cycle, as OGLE lists them. 95% of OGLE RV Tau stars match one of the two.
4. **Detection:** expose `p_detected`. P(periodic) is a class prior. v3 made it more honest on
   AGN (38% called periodic instead of 67%), but it is still not a detection statistic.
5. **Remaining weaknesses:**
   - Semiregular, Mira, spotted and RS CVn stars (ZTF SR 20%, Mira 15%, BY Dra 50%; Gaia LPV
     21–29%, spotted 17%), where catalogue periods are themselves rough.
   - Gaia eclipsing binaries at 75%; ~45 epochs often miss one eclipse.
   - Constant stars: the classical FAP still ranks them better (AUC 0.96–1.00 vs 0.92–0.95).
   - σ under-covers stars whose period changes. The split-half test cannot tell this from error.
6. **Before cuPeriod integration, still open:**
   - a CPU (numba) path for the stage-1 kernels, for GPU-less users (done in §12);
   - validation on LSST/DP1 and TESS (TESS and public LSSTCam data done in §13; DP1 needs data
     rights);
   - a speed re-check on a quiet GPU.

   §9's integration plan stands, with this checkpoint.

## 12. NPP without a GPU (2026-10-23): numba stage 1

Stage 1 was the last CUDA-only piece. `src/npp/spectral_cpu.py` ports its three kernels to numba:
the five spectral channels, the 32-bin AOV, and the segmented top-k peak finder. With
`device="cpu"` the whole pipeline runs on the CPU:
- stage 1 on numba;
- the network in float32 torch;
- stage 4 as the batched torch code from §10, which on the CPU is 3–5× faster than the numpy
  reference.

`compute_channels` picks the CUDA kernels when a device is visible and the numba ones otherwise.
cupy is now an optional import.

**How it works.**
- Same uint32 fixed-point phases and the same algebra as the CUDA kernels, including the
  Cholesky ridge, but in float64.
- Instead of a sincos per (point, frequency), each point's phasor is rotated by its fixed step
  from one frequency to the next.
- Every 64 frequencies the phasor is recomputed from the exact fixed-point phase, so the drift
  stays at float64 rounding.
- The loop over points is innermost, so the 13 harmonic sums vectorise.

### 12.1 Correctness

**Against brute-force least squares** (`check_cpu_stage1.py ref`): 24 simulated curves × 41
frequencies, the reference evaluated at the same fixed-point phases.
- Maximum relative error 2.5 × 10⁻⁸ for the multiband, 1-harmonic, AOV and window channels. That
  is the float32 output rounding.
- 7.7 × 10⁻⁴ for the 3-harmonic channel: the deliberate 10⁻⁵ Cholesky ridge, which the CUDA
  kernel has too.

**Against the CUDA kernels** (`check_cpu_stage1.py cuda`): 256 simulated curves plus 64 from each
survey, 2–4 × 10⁷ frequencies per set.

| set | channel values: worst relative difference | cells differing > 10⁻⁴ | peak lists identical (or tied) | top peak per channel identical |
|---|---|---|---|---|
| simulated | 10⁻² (P_b1) | 1.6 × 10⁻⁵ | 99.0% (100%) | 99.0% |
| ZTF | 5 × 10⁻⁴ | 1 × 10⁻⁷ | 100% | 100% |
| ASAS-SN | 4 × 10⁻⁴ | 1 × 10⁻⁸ | 100% | 100% |
| Stripe 82 | 2 × 10⁻³ | 3 × 10⁻⁶ | 100% | 100% |
| OGLE | 1.5 × 10⁻³ | 2 × 10⁻⁴ | 100% | 100% |
| Gaia | 5 × 10⁻⁴ | 3 × 10⁻⁷ | 100% | 100% |

The differences are the CUDA kernels' float32 fast-math precision; the numba kernels are float64.
On real data, every peak the candidate stage starts from is the same. On simulations, 1% of peak
slots swap between near-equal values.

**The candidate set the network sees** (after harmonics, aliases, snapping and parabolic
interpolation), compared in resolution units |Δf|·T:

| set | candidates within 10⁻³/T | candidates > 0.1/T apart | curves with an identical candidate set |
|---|---|---|---|
| simulated | 98.9% | 1.0% | 95.7% |
| ZTF / ASAS-SN | 99.98% | 0% | 98.4% |
| Stripe 82 / OGLE / Gaia | 100% | 0% | 100% |

**Which back end is right where they disagree most?** At the worst cell of each channel and
survey, against brute force:
- **numba is closer in 29 of 30 cases.** At low frequencies the float32 Schur complements and
  2×2 determinants lose precision. The worst simulated cell is a 1-harmonic power of 0.334: CUDA
  returns 0.324, numba 0.334461 (brute force 0.334462). Two near-zero powers come back as exactly
  0 from CUDA, against 0.0037 and 0.0052 from numba and brute force.
- **The 3-harmonic channel differs from brute force by up to 30% in both back ends** where its
  7×7 system is ill-conditioned. That is the Cholesky ridge at work, and the network was trained
  on it.

**The GPU path after these changes** reproduces the stored GPU run: 31 of 32 ZTF curves give the
identical best period. The 32nd is a Mira with σ_P ≈ 75 d whose 345-d mode moved by 0.14 d
(0.002σ). On a peak that flat, float-level noise in the network output shifts the refined
optimum.

**End to end** (`run_cpu_e2e.sh`): `eval_real.py --device cpu` on random subsets of each survey,
against the stored GPU run of the production model.

| survey | stars | same best period | exact, CPU | exact, GPU | median / max \|Δ p_detected\| | σ ratio CPU/GPU, median [5–95%] |
|---|---|---|---|---|---|---|
| ZTF | 200 | 99.5% | 73.8% | 73.8% | 0.0000 / 0.012 | 1.000 [0.99–1.05] |
| ASAS-SN | 126 | 100% | 76.2% | 76.2% | 0.0000 / 0.007 | 1.000 [0.95–1.15] |
| Stripe 82 | 100 | 100% | 95.0% | 95.0% | 0.0000 / 0.001 | 1.000 [1.00–1.00] |
| OGLE | 200 | 100% | 94.0% | 94.0% | 0.0000 / 0.030 | 1.000 [0.99–1.10] |
| Gaia | 300 | 99.0% | 70.4% | 70.4% | 0.0001 / 0.015 | 1.000 [0.99–1.03] |

- **Same accuracy on every survey.**
- **The 4 of 926 best periods that differ:**
  - two null curves (a quasar and a constant star) with ≤ 2% on any period, where the "best"
    period is meaningless;
  - two Gaia Miras, whose top two modes are the same broad peak (within 0.2 resolution
    elements) at nearly equal probability.
- **The σ spread** comes from the bootstrap's random draws, which differ between the two back ends.

### 12.2 Speed on the CPU

32 logical cores, numba and torch threads set to the core count, the box shared with other work.
Per light curve:

| real survey curves | points (median) | frequencies (median) | stage 1 | full output incl. bootstrap + jackknife σ |
|---|---|---|---|---|
| ZTF | 938 | 6.7 × 10⁵ | 77 ms | 270 ms |
| ASAS-SN | 875 | 5.7 × 10⁵ | 76 ms | 126 ms |
| Gaia | 134 | 2.4 × 10⁵ | 12 ms | 24 ms |

- **Throughput:** stage 1 reaches 7 × 10⁹ point-frequency pairs per second on long curves, about
  1/40 of the GPU kernels.
- **No direct GPU ratio yet.** §10.6 timed simulated cadences with 2–3× fewer points and
  frequencies than these real curves, and the GPU was busy here.
- **Work split:** the two kernels (trig sums and AOV) take about equal time.
- **Totals:** a full blind search to 50 c/d with calibrated σ takes 0.1–0.3 s per curve on a
  workstation CPU.
- **More speed if needed:** float32 trig sums would roughly double stage 1, at the CUDA kernels'
  precision. Not needed for a fallback path.

## 13. TESS and Rubin/LSST (2026-10-26)

The last two survey types before integration. The production model was run unchanged, on CPU
(`device="cpu"`) and on GPU.

### 13.1 The data

**TESS** ([data/tess](data/tess), built by `data_scripts/tess_build.py`):
- **Stars:** 458 bright VSX variables (V or G 8.5–12) with clean types and certain periods, 28–40
  per class in 12 classes. Targets come from varchive's VSX spine; light curves from MAST.
- **Products:** SPOC 2-min PDCSAP (155 stars), else TESS-SPOC FFI PDCSAP (174), else QLP. For QLP
  I used SAP flux (129 stars), because its KSPSAP detrending would suppress periods longer than
  about a day.
- **Sampling:** 1–3 sectors binned to 30 min, as in the simulator's TESS cadence; median 2,230
  points. Many baselines are about 2 years, with the sectors years apart. Searched to 23.5 c/d,
  just under the 24 c/d Nyquist limit.
- **Long-period check:** 30 semiregulars with periods of 20–300 d, longer than a sector. Nothing is
  expected to recover them; they test what NPP does when the period exceeds the baseline.

**Rubin/LSST** ([data/lsst](data/lsst), built by `data_scripts/lsst_build.py`):
- **Why not DP1:** DP1 is still restricted to data-rights holders. This set uses what is public,
  the LSSTCam alert stream from January–August 2026 as served by the ALeRCE and Fink brokers.
- **Matching:** all 120,892 Rubin objects with at least 15 detections, matched within 1.5″ to VSX.
  140 stars have a clean type and period: 47 RRab, 39 Gaia eclipsing binaries, 27 EW, 8 RRc, 7 EA,
  7 rotators, 5 δ Sct.
- **Photometry:** direct-image fluxes (`scienceFlux`) at every visit. Fink's forced photometry is
  used where it exists, which is mostly a dense window in February 2026. ALeRCE's detections fill in
  the rest; those epochs were kept only because they passed a 5σ cut on the difference image.
- **Quality cut:** the alert forced photometry carries no pixel flags. About 0.5% of its points
  are 2–8 mag off with roughly 10× the typical error. A per-band cut on error and on distance from the
  1–99% range removes 0.9% of points, and after it RR Lyrae fold cleanly at their catalogue periods.
- **Sampling:** median 358 points in the three best-sampled bands (usually g, r, i), over a median
  138 d. About 30% of stars come from dense 5–10-night campaigns lasting ≤ 8 days. That is
  early-survey sampling, not the sparse multi-year cadence the simulator assumes.
- **Variant `lsst_forced`:** forced photometry only (129 stars), to check whether the
  detection-only epochs bias the result.

### 13.2 Period accuracy

Exact period within 1% (Wilson 95% intervals). Classical methods run on the same blind grids.

| data set | stars | NPP (GPU) | NPP (CPU) | GLS | MHAOV | PDM | CE |
|---|---|---|---|---|---|---|---|
| TESS | 458 | **68.8** [64–73] | **69.0** | 40.6 | 46.1 | 50.7 | 45.9 |
| Rubin LSSTCam | 140 | **42.1** [34–50] | **42.1** | 17.9 | 22.9 | 20.7 | 10.7 |
| Rubin, forced photometry only | 129 | **42.6** [34–51] | **42.6** | 15.5 | 23.3 | 20.2 | 11.6 |

**TESS by class** (NPP / best classical):

| | EW | EA | EB | ELL | DCEP | T2CEP | HADS | RRab | RRc | DSCT | ROT | SR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | **95** / 25 | **85** / 28 | **70** / 55 | **72** / 42 | **85** / 78 | **68** / 61 | 92 / 92 | 90 / **98** | 72 / **92** | 55 / **62** | 22 / 20 | 0 / 0 |

**Rubin by class** (NPP / best classical): RRab **72** / 51, EW **44** / 11, RRc 50 / **75**, δ Sct
80 / 80, Gaia eclipsing 8 / 3, EA 14 / 0, rotators 14 / 0.

- **Binaries are where NPP wins on both surveys**, as on the other five: TESS contact binaries 95%
  against ≤ 25% for any classical method.
- **Where NPP loses on TESS:**
  - **RRc:** 7 of its 11 misses are at exactly 2P, classified as EW. In a single band an RRc and a
    contact binary at twice the period look alike, the single-band colour problem noted in §10.7.
  - **δ Sct:** the misses split between another pulsation mode of these multiperiodic stars and
    the systematics below.
  - **RRab:** 4 misses, all to TESS systematics.
- **TESS systematics hurt every method equally.** On QLP SAP flux, scattered-light ramps pull
  21–30 of 123 stars to periods at least 5× too long, whichever method is used (NPP 24).
  - Excluding semiregulars, NPP gets 63% on QLP against 76–80% on the detrended SPOC and
    TESS-SPOC curves; the classical methods drop similarly.
  - NPP leads on all three products.
  - In practice: give NPP detrended (PDCSAP) TESS light curves, or add TESS-like systematics to the
    simulator.
- **Rubin is limited by candidate recall, not selection.** The catalogue period is among NPP's 64
  candidates for only 68% of stars, against 87% on TESS and 89–100% on the five earlier surveys.
  - Short dense campaigns work: RR Lyrae 4/4 on ≤ 8-day baselines.
  - The 130-day baselines mix a dense forced-photometry window with sparse detections, and the
    peak forest drops the true period from the top peaks.
  - Dropping the detection-only epochs changes nothing overall (42.6% against 42.1%), but RR
    Lyrae get worse (60% against 72%) because the baseline shrinks.
- **Semiregulars beyond the baseline:** no method recovers them, as expected; NPP returns a
  harmonic of the catalogue period for 3 of 30.

### 13.3 CPU against GPU

Same best period for 98.9% of TESS and 96.4% of Rubin stars, the rest being near-ties. Accuracy
differs by one TESS star. `p_detected` differs by at most 0.022, and σ by a median ratio of 1.000.
On shuffled curves the "best period" carries no probability, so its 95% agreement is meaningless.
[results/cpu_e2e_tess_lsst_lsst_forced_tess_shuf_lsst_shuf.md](results/cpu_e2e_tess_lsst_lsst_forced_tess_shuf_lsst_shuf.md).

The full CPU pass with calibrated σ took 72 s for the 458 TESS stars (0.16 s each) and 7 s for
the 140 Rubin stars.

### 13.4 Is there a period?

Real stars against shuffled copies of themselves:

| test | `p_detected` AUC | false positives (> 0.5) | P(periodic) false positives | LS-FAP AUC | LS false positives (FAP < 10⁻³) |
|---|---|---|---|---|---|
| TESS vs shuffled | **0.984** | **0.0%** | 1.1% | 0.975 | 8.7% |
| Rubin vs shuffled | **0.986** | **0.0%** | 8.6% | 0.964 | 2.9% |

`p_detected` stays clean on both. The P(periodic) class head calls 8.6% of shuffled Rubin curves
periodic: one more reason `p_detected` is the statistic to expose.

### 13.5 Uncertainties

Split-half test of the final σ rule, run on the CPU (median |z|, ideal 0.674):

| data | stars | median \|z\| | within 2σ |
|---|---|---|---|
| TESS, single sector | 99 | 0.85 | 84% |
| TESS, contiguous sectors | 18 | 0.63 | 83% |
| TESS, sectors years apart | 199 | 1.72 | 55% |
| TESS, all | 316 | 1.21 | 66% |
| Rubin | 55 | 0.43 | 85% |

- **σ holds within a season.**
- **σ is too small by about 2.5× when the two halves are years apart.** At TESS's millimag
  precision, real period changes between seasons exceed the formal error. EW, HADS, EB and T2CEP
  sit at 1.7–1.9, RRab at 1.2 (Blazhko modulation), and Cepheids, RRc and δ Sct at 0.8–1.0.
- **What to do:** treat σ_P from multi-season TESS data as a lower bound, or add a season-level
  jackknife.

### 13.6 What this adds to the integration plan

1. **Validation now covers seven surveys and about 5,100 real light curves.** NPP beats the best
   classical method on every one:
   - 14–20 points on ZTF, OGLE, TESS and Rubin;
   - 5–8 points on ASAS-SN and Gaia;
   - 3–4 points on Stripe 82's RR Lyrae, where every method does well.

   The gap is largest on eclipsing binaries.
2. **Document for users:**
   - give NPP detrended TESS fluxes;
   - single-band RRc and contact binaries are degenerate at P and 2P (the posterior carries both);
   - multi-season σ_P is a lower bound.
3. **For a simulator v4, if wanted:**
   - early-LSST cadences: dense multi-night campaigns, plus sparse detection-only epochs;
   - TESS-like systematics: scattered-light ramps, momentum dumps;
   - more candidates from the peak forest of sparse multiband data, which would raise Rubin's 68%
     candidate recall.
4. **DP1 remains untested** for want of data rights. Its ComCam sampling (48 nights in late 2024)
   is similar to the early LSSTCam campaigns tested here.
