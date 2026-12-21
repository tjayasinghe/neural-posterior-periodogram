# Gaia DR3 three-band (G, BP, RP) validation set (real data)

This is a real-data validation set for the neural periodogram. It holds Gaia DR3 epoch photometry in G, BP
and RP for **1100 periodic variables** in 11 classes (100 each) from the DR3 Specific Object Studies (SOS),
with VSX cross-matches, plus **200 AGN** (DR3 variability classifier) and **200 photometrically constant
stars** from the Gaia Andromeda Photometric Survey (GAPS) field. The AGN and the constant stars are the
aperiodic real nulls. The format mirrors `../ztf/ztf_validation.parquet` (see `../ztf/README.md`).

* Built 2026-10-22. **Data provenance: the user's own archive project `varchive`, read-only.** Nothing was
  fetched from the Gaia archive or any other network service, nothing was written into varchive, and no
  varchive code was imported or run. What was read, and what varchive itself fetched, is listed under
  [Data provenance](#data-provenance-varchive-read-only).
* Gaia release: **DR3** (epoch photometry 2014-07-25 … 2017-05-28, ~34 months). VSX: the AAVSO `vsx_csv.dat.gz`
  dump of 2026-08-23 that varchive's spine is built from.
* Reproduce: see [Reproducing](#reproducing). Scripts are `../../data_scripts/gaia_*.py`.

## Files

| file | content |
|---|---|
| `gaia_validation.parquet` | **The dataset.** Long format, one row per (source, band). 4500 rows, 1500 sources, 8.9 MB, zstd. |
| `gaia_validation_summary.json` | Machine-readable version of the tables below, plus `selection_stats.json`. |
| `targets.csv` | The 1500 selected targets (one row per source) with every catalogue column. All 1500 survived the light-curve cuts. |
| `selection_stats.json` | Pool sizes, thinning factors, tiers, the LPV threshold calibration, the GAPS-edge check, and Gaia-vs-VSX agreement on the whole (thinned) selection pools. |
| `catalogs/` | Column-projected extracts of the varchive tables (parquet, 430 MB). A re-run of the selection reads these and does not touch varchive. |
| `raw/` | The extracted light-curve rows, one parquet per HATS leaf (`<leaf>.parquet`, 525 files, 11 MB), copied unchanged from varchive's curve store. Used only for these extracts. |
| `extract_manifest.jsonl` | One JSON line per leaf read: targets, targets found, rows, leaf rows, seconds, UTC time. |
| `select.log`, `extract.log`, `build.log` | Run logs. |

Load it like this:

```python
import pandas as pd
df = pd.read_parquet("data/gaia/gaia_validation.parquet")
g = df[(df.set == "periodic") & (df.band == "G")]
t, m, e = g.iloc[0][["time", "mag", "mag_err"]]        # numpy float64 arrays; time = BJD_TDB (full JD)
gold = df[df.gold]                                       # Gaia period confirmed by an independent VSX period
```

## Data provenance (varchive, read-only)

All paths are relative to `C:\Users\thari\Documents\GitHub\varchive\staging\` unless marked NAS.

| what | varchive file(s) | rows | used for |
|---|---|---|---|
| DR3 SOS + classifier + spurious tables | `xmatch/tier_a/vari/<table>/*.parquet` | full tables (below) | periods, classes, EB geometry, spurious flags |
| per-star curve summaries | `gaia/sources/Norder*_Npix*.parquet` (1305 leaves) | 11,754,237 stars × 3 bands | G magnitude, epoch counts, 5–95% ranges, positions, HATS leaf |
| Gaia ↔ VSX links | `links/gaia/links.parquet` | 10,056,782 (9,999,338 adopted) | VSX cross-match |
| VSX spine with `varchive_id` | `identity/spine_identified.parquet` | 10,304,684 | VSX name, type, period, epoch |
| SOS/VSX join + provenance | `xmatch/tier_a/gaia_vari.parquet` | 9,999,338 | `vsx_period_provenance` (reported, see below) |
| gaia_source columns | `xmatch/tier_a/gaia.parquet` | 9,999,338 | mean G/BP/RP, parallax, pm, RUWE, phot_variable_flag (VSX-linked stars only) |
| light curves | NAS `//laughtale56/Local Backups/varchive/staging_archive/gaia/curves/Norder*_Npix*.parquet` | 1,554,036,289 epochs | `native_id, band, bjd_tdb, mag, mag_err, detected, gaia_time` |

varchive fetched the DR3 tables on 2026-08-27 from the Gaia TAP service (`https://gea.esac.esa.int/tap-server/tap`,
run `tiera-2026.08.26`), as column-projected async jobs in `source_id` chunks. **Every table closes exactly
against the archive's own `COUNT(*)`** (`xmatch/tier_a/gaia_vari_report.json`). The equivalent ADQL, in
case the set has to be rebuilt from the archive itself, is:

```sql
SELECT source_id, fund_freq1, best_classification            FROM gaiadr3.vari_rrlyrae               -- 271,779
SELECT source_id, fund_freq1, type_best_classification       FROM gaiadr3.vari_cepheid               --  15,021
SELECT source_id, frequency, frequency_error, derived_primary_ecl_depth, derived_primary_ecl_duration,
       derived_primary_ecl_phase, derived_secondary_ecl_depth, derived_secondary_ecl_duration,
       derived_secondary_ecl_phase, reference_time             FROM gaiadr3.vari_eclipsing_binary      -- 2,184,477
SELECT source_id, frequency, is_cstar                         FROM gaiadr3.vari_long_period_variable  -- 1,720,588
SELECT source_id, frequency1, fap_g_freq1                     FROM gaiadr3.vari_ms_oscillator         --  54,476
SELECT source_id, best_rotation_period, best_rotation_period_error FROM gaiadr3.vari_rotation_modulation -- 474,026
SELECT source_id, best_class_name, best_class_score, classifier_name FROM gaiadr3.vari_classifier_result -- 9,976,881
SELECT source_id, spearman_corr_exf_g_fov, spearman_corr_exf_bp, spearman_corr_exf_rp, spearman_corr_ipd_g_fov,
       spearman_corr_ipd_bp, spearman_corr_ipd_rp, scan_angle_model_ampl_sig_g_fov, gls_freq_g_fov,
       gls_freq_fap_g_fov, num_obs_g_fov                       FROM gaiadr3.vari_spurious_signals      -- 11,754,237
```

The light curves are varchive's ingest of the `gaia_dr3_epoch_phot` HATS collection, i.e. **all** DR3 epoch
photometry: 11,754,237 sources, the 10.5 M variability candidates plus the GAPS field. varchive closed the
ingest against the publisher's `hats_nrows` and per-band null counts (its CLAUDE.md, "T4-gaia").

**What varchive did not keep**, and how this set works around it:
* `pf` / `p1_o` (RR Lyrae, Cepheids). Only `fund_freq1` is stored, so the period is `1/fund_freq1`. This is the
  fitted frequency the DR3 periods come from: the 151,882 VSX records that are Gaia DR3 imports of RR Lyrae
  quote `1/fund_freq1` to their last digit in 94.5% of cases, and all but 4 to |ΔP|/P < 1e-5.
* `mode_best_classification` (Cepheids). The DCEP mode is taken from the **VSX type**: `DCEP` → DCEP_F, `DCEPS` →
  DCEP_1O. For "Gaia DR3 …" VSX records (61% of the DCEP_F pool, 90% of the DCEP_1O pool) that type is Gaia's own
  mode rendered by VSX. For the others it is the literature classification (OGLE, GCVS, ASAS-SN, …). `DCEPS:`
  (uncertain), `DCEP(B)` and `DCEPS(B)` (multi-mode) are excluded.
* `vari_long_period_variable.amplitude`, `vari_ms_oscillator.amplitude_g_freq1`, `vari_eclipsing_binary.model_type`
  and `vari_agn`. See the LPV, DSCT, ECL and AGN paragraphs below.
* gaia_source for stars that are not in VSX (the AGN and the constant stars), so no parallax or proper-motion
  vetting is possible for them.

## Selection

Everything is seeded (`SEED = 20261022`) and deterministic given the cached extracts.

**Common cuts for the periodic set.** G median magnitude of the published curve (varchive summary, detected
epochs) 13–19. At least 15 good G epochs. **Not flagged spurious in G**: |Spearman r| > 0.7 for
`spearman_corr_exf_g_fov` or `spearman_corr_ipd_g_fov` in `vari_spurious_signals` (the table is described by Holl
et al. 2023, A&A 674, A25; this is the rule varchive applies, which it attributes to Distefano et al. 2023). This
removed 8452 pool stars, and the flag agrees with varchive's own `gaia_spurious_g_fov` on 264,019 of 264,019 stars. A star in two SOS tables keeps the first
class in the order of the class table below. The largest pools are first thinned with a hash of `source_id`
(`thin_mask`; plain `source_id % k` is useless because every DR3 id has 7 trailing zero bits): RRab ÷3,
RRc ÷2, ECL ÷30, LPV ÷6, ROT ÷8, AGN ÷15.

| class_label | DR3 table and selection | period (`period` = `gaia_period`) | pool after cuts |
|---|---|---|---|
| RRab | `vari_rrlyrae`, `best_classification = 'RRab'` | `1/fund_freq1` (= `pf`) | 33,896 |
| RRc | `vari_rrlyrae`, `best_classification = 'RRc'` (RRd excluded) | `1/fund_freq1` (= `p1_o`) | 22,009 |
| DCEP_F | `vari_cepheid`, `type_best_classification = 'DCEP'`, VSX type `DCEP` | `1/fund_freq1` | 5,892 |
| DCEP_1O | same, VSX type `DCEPS` | `1/fund_freq1` | 3,022 |
| T2CEP | `vari_cepheid`, `'T2CEP'` | `1/fund_freq1` | 1,248 |
| ACEP | `vari_cepheid`, `'ACEP'` | `1/fund_freq1` | 380 |
| ECL | `vari_eclipsing_binary`, 50 detached + 50 contact-like (below) | `1/frequency` (orbital) | 10,068 det. / 20,142 cont. |
| LPV_MIRA | `vari_long_period_variable` with a `frequency`, G 5–95% range ≥ 0.75 mag | `1/frequency` | 10,888 |
| LPV_SR | same, range < 0.75 mag | `1/frequency` | 36,867 |
| DSCT | `vari_classifier_result.best_class_name = 'DSCT\|GDOR\|SXPHE'` and `vari_ms_oscillator.frequency1 ≥ 5 d⁻¹` | `1/frequency1` | 28,953 |
| ROT | `vari_rotation_modulation` | `best_rotation_period` | 56,585 |

`period_source` spells out the table and column for every row.

* **Eclipsing-binary period convention.** `period = 1/vari_eclipsing_binary.frequency`, which is the
  **orbital** period. The two-Gaussian model puts the primary and secondary eclipse in one cycle of
  `frequency` (Mowlavi et al. 2023, A&A 674, A16), varchive's `gaia_eb_period_d` equals `1/frequency` for all
  428,870 spine EBs, and varchive ADR 0070 found Gaia's EB periods equal to SB9 spectroscopic orbits for 73 of 73
  stars. VSX agrees: 90 of 96 selected ECL with a VSX period are at 1×, 2 at 2× and 1 at 0.5×. Do not halve it.
* **ECL morphology** (`ecl_morph`) comes from Gaia's geometry, because `model_type` was not kept.
  `eb_primary_duration` (phase fraction; the table caps it at 0.40) ≤ 0.15 means `detached`, ≥ 0.35 means
  `contact_like`, and anything between is `intermediate` (not selected). Calibration on non-Gaia VSX types in a
  20k-star pool: VSX EA median duration 0.17, EW 0.40. Below 0.15 the VSX types are 49% EA, 17% E and 9% EW.
  Selected: detached P median 1.79 d (VSX types EA 19, E 18, EW 6), contact-like P median 0.34 d (EW 31, E 7, EB 4).
* **Mira-like vs SR-like LPVs.** varchive kept no DR3 `amplitude`, so the amplitude is the **G-band 5–95% range
  of the published curve** (`g_amp_p05_p95`; the per-band `amp_p05_p95` recomputed from the cleaned curve is also
  given). The 0.75 mag threshold is calibrated on stars whose VSX record is *not* a Gaia import: VSX type `M` (n =
  7056, median range 2.03 mag) against `SR/SRA/SRB/SRC/SRD` (n = 7692, median 0.28). The balanced accuracy is
  0.968 (98.6% of M above, 95.0% of SR below). `lpv_is_cstar` is DR3's carbon-star flag.
* **δ Sct / SX Phe.** DR3 publishes `vari_ms_oscillator` for the `DSCT|GDOR|SXPHE` classifier class (it also holds
  some SPB/BCEP/BE stars, hence the class check). `frequency1` is the best (dominant) frequency. ≥ 5 d⁻¹
  (P ≤ 0.2 d) separates δ Sct / SX Phe from γ Dor. The selected periods are 0.041–0.16 d.
* **Sky spread and "many epochs".** The sky is split into 48 equal-area cells (6 bands equal in sin δ × 8 RA
  bins). Within a cell stars are ranked by good G epochs (`g_n_detected`). 100 per class are drawn round-robin
  over the cells (best remaining star of each non-empty cell, cells in random order):
  * **tier `vsx_indep`**: 60 drawn first from stars with an *independent* VSX period (next section);
  * **tier `open`**: the remaining 40 drawn from the rest of the pool.

  As in the ZTF set, the selection looks only at whether an independent VSX period *exists*, never at whether it
  agrees.

**AGN (200).** `vari_classifier_result.best_class_name = 'AGN'` (classifier `nTransits:5+`): 1,035,207 sources,
the same population as DR3's `vari_agn` table (which varchive did not fetch). Cuts: G median 15–19.5,
≥ 15 good G epochs, |b| ≥ 20°, not in any SOS table, and no VSX link with a stellar type (36 removed from the
thinned pool). That leaves 8853. Picked round-robin over the 48 sky cells × 3 G bins (< 18, 18–18.8, > 18.8),
taking the highest `clf_score` first. Median score 0.985, G 16.9–19.0, median 18.6. No quasar catalogue,
parallax or proper motion was available to vet them.

**Constant stars (200), from GAPS.** DR3 published epoch photometry for all Gaia sources within 5.5° of M31
(~1.26 million), not preselected for variability (Evans et al. 2023, A&A 674, A4; the DR3 summary paper,
Vallenari et al. 2023, describes GAPS the same way; the gaia_source flag is `in_andromeda_survey`). Everywhere
else DR3 epoch photometry exists only for variability candidates. (The DR3 online documentation pages
returned HTTP 503 on 2026-10-22, so this was confirmed from the papers' abstracts and summaries.) **It was also
checked on the curve store itself.** The surface density of sources with epoch photometry is 13,055 deg⁻² at
5.4–5.5° from M31 (ICRS 10.684708°, +41.268750°) and 187 deg⁻² at 5.5–5.6° (~134 deg⁻² beyond). In G 14–18,
97.9% of the sources inside 5.5° have no classifier row and no SOS row, against 2–15% of those just outside
(`selection_stats.json: gaps_edge_G14_18`). "Non-variable" is therefore defined as:
inside 5.5°, **not in `vari_classifier_result` and not in any SOS table** (stand-ins for the unfetched
`vari_summary` / `phot_variable_flag`), plus:
* G median 14–18, ≥ 15 good G epochs;
* no VSX link (324 removed);
* outside an ellipse on the M31 disk, M32 and NGC 205 (a = 2.0°, b = 0.7°, PA = 38°; 13,971 removed), which is
  crowded and full of M31 members;
* residual-variable guard: G 5–95% range < 2× the running median of the pool at the same magnitude (0.25 mag
  bins; 40,319 of 289,095 removed).

This leaves 248,776. 200 are drawn at random, round-robin over 4 G bins (14–15–16–17–18) × 4 position-angle
quadrants around M31.

`source_id` is `GDR3_<Gaia DR3 source_id>`. `gaia_id` is the integer id (int64; never cast it through float64).

## VSX cross-match and "independent" periods

VSX comes from varchive's adopted Gaia ↔ VSX links. Both catalogues are propagated to J2000 and matched
within **0.30″**, a radius varchive measured at 0.73% chance links (its ADR 0052/0053). VSX records named
"Gaia DR3 <id>" are linked by id. The nearest adopted link is used, and no selected star has more than one.
1050 of the 1100 periodic stars have a VSX record (249 by id, 801 by position, median separation 0.047″,
max 0.30″). None of the AGN or constant stars has one.

VSX imported Gaia: 8.0 M of its 10.3 M records are "Gaia DR3 …" imports (varchive), more came from DR2, and
some older records were revised with Gaia periods. `vsx_indep_class` classifies each VSX period:

| `vsx_indep_class` | rule | selected periodic stars |
|---|---|---|
| `copy_name` | VSX name is a Gaia DR2/EDR3/DR3 designation | 258 |
| `copy_digits` | non-Gaia name, but the VSX period equals the Gaia DR3 period (×1, ×2 or ×0.5) after rounding to the decimals VSX quotes, at an informative precision (half a unit of the last digit ≤ 1e-6 P) | 0 (in the pools: 0–7% of non-Gaia-named records, e.g. RRab 1.5%, ECL 0.8%, DSCT 7%) |
| `ambiguous` | the same digit match at a coarser quoted precision: could be a rounded copy or a genuine agreement | 29 |
| `independent` | any other VSX period | 749 |
| `none` | no VSX period | 64 |

`vsx_period_independent = (vsx_indep_class == "independent")`, and **`gold = periodic & vsx_period_independent &
vsx_period_relation == "1x"`** (VSX period within 1% of the Gaia period).

Why not varchive's own `vsx_period_provenance` (it is in the table, as `vsx_period_provenance`): varchive calls a
VSX period `gaia_derived` whenever |P_vsx/P_gaia − 1| < 1e-3, the valley of its copy-vs-disagreement histogram.
That is an agreement test, not a provenance test. Independent determinations of RR Lyrae, Cepheid and EB
periods typically agree with Gaia's to 1e-5…1e-4. For example, 14,625 of 14,891 OGLE-BLG RR Lyrae and 3,973 of 4,067
ASAS-SN RRab records are `gaia_derived` under that rule. Genuine copies, by contrast, sit at 1e-7…1e-5 and carry
Gaia names. Used as the independence flag, it would leave gold only the 0.1–1% disagreements: **57 gold stars
instead of 543**, and 0 for RRab. The name + quoted-digits rule above follows the ZTF set's heuristic.

## Light-curve retrieval and cleaning

1. **Leaves.** varchive's per-star summaries give every target's HATS leaf. The 1500 targets sit in 525 leaves.
2. **Extraction.** For each leaf, the NAS file is opened once as a file object, the `native_id` column is read,
   and only the target rows of all columns are kept. They are written unchanged to `raw/<leaf>.parquet`. Two
   leaves were read at a time. All 525 leaves and all 1500 targets were found, with 0 failures, in 2 min.
3. **Cleaning**, per source and band (G, BP, RP):
   * keep `detected == True`, finite `mag` and `mag_err`, `mag_err > 0`. varchive's adapter bakes Gaia's per-band
     rejected-transit flags (DR3 `rejected_by_variability`; every epoch without a magnitude also carries it) and
     a `flux_over_error` floor into `detected` (varchive ADR 0041 §7, 0056, 0057 §5). Overall 2.2% (G), 2.9% (BP)
     and 3.5% (RP) of the published epochs of these stars are dropped;
   * drop exact duplicate epochs (a few DR3 sources are published three times);
   * drop a BP/RP band with < 5 good epochs, and **drop the source if G has < 15 good epochs** (none dropped;
     the minimum is G 21, BP 8, RP 7);
   * no sigma clipping and no error renormalisation.
4. **Time system.** `time` is varchive's `bjd_tdb`: **barycentric JD in TDB, full JD** (2456863.95 … 2457901.87).
   `gaia_time` is Gaia's own epoch time, **BJD in TCB − 2455197.5 d** (1666.45 … 2704.37), i.e. the DR3
   `g_transit_time` / `bp_obs_time` / `rp_obs_time`. G is the field-of-view transit time, BP/RP their own
   observation times. varchive ADR 0041 confirms the offset on real data, and here `gaia_time + 2455197.5`
   maps to 2014-07-25 … 2017-05-28, DR3's observation window. The two differ by TCB − TDB = 19.10 ± 0.25 s
   (`tcb_minus_tdb_s`), which matches L_B × (t − 1977) ≈ 19.1 s at 2016. Both are barycentric, so either can be
   used for period searches. Subtract an offset before any float32 computation.
5. **`mag_err`** is varchive's stored per-epoch error: the DR3 `flux_over_error` converted to magnitudes
   (≈ 1.0857 / flux_over_error), with **no** additional error floor (the smallest stored values are ~2e-5 mag).
   varchive adds Gaia's "additional single-transit error" only at compute time, so it is not in these files.

## Counts

All 1500 targets were kept, and every source has all three bands.

| set | class | n | median n_det G / BP / RP | median G (mag) | gold |
|---|---|---|---|---|---|
| periodic | RRab | 100 | 90 / 85 / 84.5 | 16.93 | 69 |
| periodic | RRc | 100 | 82.5 / 80 / 79.5 | 16.43 | 59 |
| periodic | DCEP_F | 100 | 60 / 58 / 58.5 | 14.61 | 73 |
| periodic | DCEP_1O | 100 | 59 / 57 / 57.5 | 15.01 | 63 |
| periodic | T2CEP | 100 | 58 / 54 / 57 | 15.37 | 68 |
| periodic | ACEP | 100 | 45.5 / 44.5 / 44.5 | 15.58 | 58 |
| periodic | ECL | 100 (50 det. + 50 cont.) | 74 / 70.5 / 70 | 15.51 | 61 |
| periodic | LPV_MIRA | 100 | 59.5 / 56 / 58 | 14.50 | 17 |
| periodic | LPV_SR | 100 | 69.5 / 68 / 68 | 13.76 | 6 |
| periodic | DSCT | 100 | 88 / 85.5 / 85 | 15.92 | 56 |
| periodic | ROT | 100 | 88 / 84 / 84 | 15.63 | 13 |
| agn | AGN | 200 | 45 / 42 / 42 | 18.64 | – |
| const | CONST | 200 | 41 / 40 / 40 | 16.00 | – |
| **total** | | **1500** | | | **543** |

Periods span 0.041 d (DSCT) to 905 d (LPV_SR). Periodic dec spans −83° to +82° (23 of the 200 DCEP are in the
Magellanic Clouds). AGN span −87° to +85°. The constant stars lie at +36° … +47° (the GAPS field).

Epochs and baseline per band (`n_det` = good epochs; baseline = last − first `time`):

| set | band | rows | median n_det | 10th–90th pct n_det | median baseline (d) | median mag_err |
|---|---|---|---|---|---|---|
| ALL | G | 1500 | 60 | 35 – 117 | 970 | 0.0028 |
| ALL | BP | 1500 | 58 | 34 – 111 | 968 | 0.0119 |
| ALL | RP | 1500 | 58 | 33 – 110 | 968 | 0.0072 |
| periodic | G | 1100 | 69 | 40 – 124 | 963 | 0.0023 |
| periodic | BP | 1100 | 66 | 38 – 117 | 962 | 0.0094 |
| periodic | RP | 1100 | 66 | 39 – 116 | 962 | 0.0052 |
| agn | G | 200 | 45 | 29 – 60 | 950 | 0.0111 |
| agn | BP | 200 | 42 | 27 – 57 | 949 | 0.0548 |
| agn | RP | 200 | 42 | 27 – 55 | 947 | 0.0493 |
| const | G | 200 | 41 | 34 – 66 | 1002 | 0.0026 |
| const | BP | 200 | 40 | 33 – 63 | 1002 | 0.0104 |
| const | RP | 200 | 40 | 32 – 61 | 1002 | 0.0079 |

Null noise levels: the constant stars have a G robust σ (1.4826·MAD) of 3.7 mmag and a median reduced χ² about
the weighted mean of 2.5 (BP 4.9, RP 3.7), so the raw per-transit errors are underestimated, as Evans et al. 2023
found for GAPS. The AGN have a G robust σ of 0.079 mag and a reduced χ² of 61 (stochastic variability).

As a sanity check, folding each periodic star's G curve at its catalogue period gives a median phase-dispersion
ratio (8 bins) of 0.07–0.13 for RR/Cep/LPV_MIRA, 0.2–0.34 for DSCT/ECL/LPV_SR and 0.92 for ROT. The same curves
with shuffled times give 1.01–1.04, so time, mag and period are consistent end to end (the weak ROT figure
reflects the classes' low amplitudes).

## Gaia vs VSX period agreement

The ratio is VSX / Gaia. "1×" means within 1%, "2×" means the VSX period is twice Gaia's (within 1%), "0.5×"
means half. "1×@5%" is the looser tolerance, which matters for LPVs.

**Final sample, independent VSX periods only** (749 of the 1100 periodic stars):

| class | n | 1× | 2× | 0.5× | other | 1×@5% |
|---|---|---|---|---|---|---|
| RRab | 69 | 69 | 0 | 0 | 0 | 69 |
| RRc | 68 | 59 | 1 | 0 | 8 | 59 |
| DCEP_F | 76 | 73 | 0 | 0 | 3 | 74 |
| DCEP_1O | 64 | 63 | 0 | 0 | 1 | 64 |
| T2CEP | 73 | 68 | 3 | 0 | 2 | 69 |
| ACEP | 65 | 58 | 3 | 0 | 4 | 58 |
| ECL | 67 | 61 | 2 | 1 | 3 | 61 |
| LPV_MIRA | 77 | 17 | 0 | 0 | 60 | 57 |
| LPV_SR | 70 | 6 | 1 | 0 | 63 | 19 |
| DSCT | 60 | 56 | 0 | 0 | 4 | 57 |
| ROT | 60 | 13 | 3 | 1 | 43 | 31 |
| **all** | **749** | **543 (72.5%)** | **13** | **2** | **191 (25.5%)** | 618 (82.5%) |
| all except LPV/ROT | 542 | 507 (93.5%) | 9 | 1 | 25 | |

**Any VSX period, copies included** (1036 stars): 1× 826 (79.7%), 2× 17, 0.5× 2, other 191. These figures are
inflated by the 258 Gaia-named copies, which agree by construction.

**Whole selection pools, independent VSX periods only** (after the cuts and thinning, before the class-balanced
draw; `selection_stats.json: pool_agreement`), % at 1×: RRab 98.3 (n = 16,011), RRc 86.7 (10,644), DCEP_F 99.0
(2,267), DCEP_1O 98.3 (292), T2CEP 87.9 (711), ACEP 90.8 (76), ECL 88.9 (11,839; 2× 205, 0.5× 482), DSCT 94.9 (3,237),
LPV_MIRA 31.8 (7,322), LPV_SR 5.4 (7,704), ROT 30.0 (853).

What the discrepancies are:
* **RRc "other"** (8) and the pool's 2× (415): daily or Gaia-scanning aliases, and RRc/EW confusion (VSX has
  3 selected RRc as EW).
* **ECL 2×/0.5×**: the usual half-orbit ambiguity of contact systems with equal minima. Gaia's EB period is the
  orbit, so a 0.5× VSX period is VSX quoting half.
* **LPVs**: Gaia's ~970-day baseline covers 1.5–4 cycles of a 300-day star, and SRs are only semi-regular, so do
  not quote LPV agreement at 1% (VSX periods come mostly from ASAS-SN, OGLE and ASAS). Mira 1×@5% is 57/77.
* **ROT**: spot periods evolve, the Gaia rotational-modulation pipeline fits segments, and many independent VSX
  periods come from ZTF/ASAS-SN BY Dra classifications at different epochs. Only 13 of 60 agree at 1%.

For high-confidence labels use `gold` (543 stars). Rows with `vsx_period_relation` "2x"/"0.5x" are good tests of
harmonic-aware scoring.

## Columns (`gaia_validation.parquet`)

Core columns, in order:

| column | type | meaning |
|---|---|---|
| `source_id` | str | `GDR3_<Gaia DR3 source_id>`. |
| `set` | str | `periodic` / `agn` / `const`. |
| `class_label` | str | RRab, RRc, DCEP_F, DCEP_1O, T2CEP, ACEP, ECL, LPV_MIRA, LPV_SR, DSCT, ROT, AGN, CONST. |
| `period` | float | Reference period (d) = the Gaia SOS period; NaN for the nulls. ECL: orbital period. |
| `period_source` | str | DR3 table and column the period comes from. |
| `gaia_period` | float | Same as `period` (kept for parity with other sets). |
| `vsx_name`, `vsx_type`, `vsx_period` | str, str, float | Adopted VSX link (varchive); null if none. |
| `vsx_period_independent` | bool | VSX period exists and is not a Gaia copy (`vsx_indep_class == "independent"`); null for nulls. |
| `vsx_period_relation` | str | VSX / Gaia: `1x` / `2x` / `0.5x` / `other` at 1%; empty if no VSX period. |
| `gold` | bool | periodic & independent & 1x. |
| `ra`, `dec` | float | Gaia DR3 position (deg, ICRS, epoch J2016.0), identical to gaia_source. |
| `band` | str | `G`, `BP`, `RP`. |
| `n_det` | int | Good epochs. |
| `baseline` | float | Last − first `time` (d). |
| `time` | list<float64> | **BJD (TDB), full JD**, sorted ascending (varchive `bjd_tdb`). |
| `mag`, `mag_err` | list<float64> | Epoch magnitude and its error (Vega, Gaia passbands). |
| `gaia_time` | list<float64> | Gaia's epoch time, BJD (TCB) − 2455197.5 d, same order. |

Further columns:

| group | columns |
|---|---|
| labels | `gaia_id` (int64), `sel_tier` (`vsx_indep`/`open`/`agn`/`const`), `sos_table`, `sos_type` (raw DR3 type: RRab/RRc/DCEP/T2CEP/ACEP/ECL/LPV/MSO/ROT), `ecl_morph`, `clf_class`, `clf_score`, `clf_name` (classifier rows for DSCT and AGN) |
| VSX | `vsx_indep_class`, `vsx_digit_match`, `vsx_period_ndec`, `vsx_period_provenance` (varchive's; see above), `vsx_epoch_hjd`, `vsx_period_uncertain_flag`, `vsx_period_limit`, `mag_max`, `mag_min`, `passband_max`, `passband_min`, `vsx_oid`, `varchive_id`, `link_method` (`native_id` = by Gaia name, `position`), `link_grade`, `link_sep_arcsec`, `link_candidates`, `n_vsx_links`, `gaia_class`, `gaia_class_score`, `gaia_period_d`, `gaia_period_table` (varchive's join) |
| SOS extras | `gaia_freq`, `gaia_freq_error` (EB), `eb_primary_depth/duration/phase`, `eb_secondary_depth/duration/phase`, `eb_reference_time` (Gaia time scale), `lpv_is_cstar`, `mso_fap_g_freq1`, `rot_period_error` |
| spurious | `spurious_g`, `spurious_bp`, `spurious_rp` (Distefano rule per band), `gls_freq_g_fov`, `gls_freq_fap_g_fov`, `num_obs_g_fov`, `scan_angle_model_ampl_sig_g_fov` |
| gaia_source (VSX-linked stars only) | `gaia_g`, `gaia_bp`, `gaia_rp`, `gaia_bp_rp`, `gaia_parallax`, `gaia_parallax_err`, `gaia_pmra`, `gaia_pmdec`, `gaia_ruwe`, `gaia_phot_variable_flag` |
| per-band diagnostics (this row's band) | `n_epochs_published`, `n_not_detected`, `median_mag`, `cat_mag` (gaia_source mean mag), `mag_offset` = median − cat, `mag_std_robust`, `amp_p05_p95`, `chi2_red_const`, `median_mag_err`, `tcb_minus_tdb_s` |
| varchive summaries (all bands, per source) | `{g,bp,rp}_n_epochs`, `_n_detected`, `_n_rejected`, `_n_low_snr`, `_mag_p05`, `_mag_median`, `_mag_p95`, `_bjd_tdb_min/max`, `_n_transits_published`; `g_amp_p05_p95`; `leaf` (HATS path), `leaf_file`; `gal_b` (AGN) |

## Reproducing

Run from the repository root with its venv. Every script takes its paths as arguments. Use `-I`;
the scripts add their own `data_scripts/` directory to `sys.path` for `gaia_common.py`.

```bash
PY=.venv/Scripts/python.exe
$PY -I data_scripts/gaia_01_select_targets.py "C:/Users/thari/Documents/GitHub/varchive/staging" data/gaia
#   ~5 min the first time (one pass over 1305 summary files + the DR3 tables); seconds when catalogs/ is cached
$PY -u -I data_scripts/gaia_02_extract_curves.py data/gaia/targets.csv \
    "//laughtale56/Local Backups/varchive/staging_archive/gaia/curves" data/gaia/raw \
    data/gaia/extract_manifest.jsonl --workers 2                        # ~2 min; resumable per leaf
$PY -I data_scripts/gaia_03_build_dataset.py data/gaia/targets.csv data/gaia/raw data/gaia \
    data/gaia/selection_stats.json                                     # ~10 s
```

Both long steps were run detached (PowerShell `Start-Process`, logs in this directory). The peak memory of the
selection is ~3 GB.

## Caveats

* **Gaia sampling.** About 40–120 epochs per band over ~970 d, in Gaia's scanning-law pattern (bursts of
  transits 106 min / 6 h apart, then weeks of nothing). Aliases come from the 63-day precession and the 4 d⁻¹
  spin harmonics, not from 1 d⁻¹. The constant stars and the AGN have fewer epochs (median 41–45) than the
  periodic stars (69), because the selection preferred many-epoch periodic stars.
* **Label noise.** The labels are Gaia's own SOS/classifier results. VSX types of non-Gaia records agree with
  the class for RRab 73/75, RRc 71/77, DCEP 144/144 (by construction: the mode is the VSX type), DSCT 58/60,
  ECL 67/70, LPV_SR 72/79 and ROT 52/60. They agree less for **T2CEP 43/77** (13 VSX DCEP, 5 DCEPS, 6 ACEP),
  **LPV_MIRA 48/82** (19 VSX SR: the split is an amplitude threshold, not a classification) and **ACEP 13/68**
  (24 VSX RRAB, 13 CWB, 12 DCEP/DCEPS). Gaia's ACEP class is heavily contaminated, so treat ACEP as
  "Cepheid-like, P = 0.4–2.5 d", even though its periods agree with VSX (58/65 at 1×).
* **The independence flag is heuristic.** A VSX record revised with a Gaia **DR2** period under a non-Gaia name
  cannot be detected, because varchive holds no DR2 periods. DR2 and DR3 share their first 22 months of data.
  The `ambiguous` class (29 stars) is excluded from gold.
* **Selection bias.** The `vsx_indep` tier (60%) prefers stars catalogued by other surveys (of the 749
  independent periods: ASAS-SN 184, ZTF 130, OGLE ≥ 72, CSS 62, GCVS-named 57, SSS 55, PS1 42), which are brighter
  and larger-amplitude. Classes are balanced, so the class priors are not the sky's. Spurious-in-G stars were
  removed from the periodic set but not from the nulls (their `spurious_*` columns are filled).
* **AGN** come from the variability classifier alone (no quasar catalogue, no parallax or proper-motion check,
  because these sources are not in VSX). The highest-score candidates were taken (median 0.985). They are
  variability-selected, so they are red-noise nulls with real variability (median G robust σ 0.08 mag).
* **Constant stars** are "not a DR3 variability candidate" plus the amplitude guard. That guard removed the 14%
  of the pool with the widest G ranges, so the set is cleaner than a random GAPS star. Their errors are
  underestimated (G χ²_red ≈ 2.5). They all lie in one 5.5° field (ecliptic latitude +33°, b = −22°), so they
  share essentially one scanning-law sampling pattern, unlike the periodic stars and the AGN.
* **Bright/faint limits.** G 13–19 for the periodic stars. LPVs and Cepheids are biased to the bright end
  (median G 13.8–15), RR Lyrae and AGN to the faint end.
* **Mag offsets.** 24 rows have |median − gaia_source mean| > 0.5 mag, all of them LPV_MIRA (large amplitude).
