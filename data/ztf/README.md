# ZTF multi-band validation set (real data)

This is a real-data validation set for the neural periodogram. It holds ZTF DR24 g/r/i light curves of
**1155 periodic variables** from 11 classes (Chen et al. 2020), with VSX cross-matches, plus
**195 quasars** (SDSS DR16Q) and **208 photometrically constant stars** (SDSS Stripe 82 standards). The quasars
and constant stars are the aperiodic real nulls.

* Built 2026-10-22. Catalogue queries and IRSA downloads were all made on 2026-10-22; per-file UTC
  timestamps are in `download_manifest.jsonl`.
* ZTF release: **`ztf_dr24`**. This was the default and newest public collection of the IRSA ZTF light-curve
  API on 2026-10-22: `COLLECTION=ztf_dr25` returns an error, and the default returns the same bytes as
  `ztf_dr24`. Epochs run from MJD 58197.12 to 60969.55 (2018-03-20 to 2025-10-21).
* Reproduce: see [Reproducing](#reproducing). Scripts are in `../../data_scripts/ztf_0*.py`.

## Files

| file | content |
|---|---|
| `ztf_validation.parquet` | **The dataset.** Long format, one row per (source, band). 4367 rows, 1558 sources, 64 MB, zstd. |
| `ztf_validation_summary.json` | Machine-readable version of every table in this README, plus the selection statistics. |
| `targets.csv` | All 1590 selected targets (one row per source) with every catalogue column. 32 of them did not survive the light-curve cuts. |
| `selection_stats.json` | Pool sizes, thinning factors, VSX agreement on the 48.5k-star Chen pool, and null-set cut counts. |
| `catalogs/` | Cached VizieR TAP / CDS XMatch responses (CSV). A re-run of the selection reads these and stays offline. |
| `raw/` | Raw IRSA responses, gzip-compressed and used only for downloads (322 MB). It holds `<source_id>.csv.gz` (light-curve API CSV) and `_tap_oids_ztf_dr24_rows*.csv.gz` (the oid lookup). |
| `download_manifest.jsonl` | One JSON line per fetched source: URL, status, rows, seconds, UTC time. |
| `download.log`, `download2.log`, `build.log` | Run logs. `download.log` is the first, purely positional run, stopped after 84 sources; see Caveats. |

Load it like this:

```python
import pandas as pd
df = pd.read_parquet("data/ztf/ztf_validation.parquet")
r = df[(df.set == "periodic") & (df.band == "r")]
t, m, e = r.iloc[0][["hmjd", "mag", "mag_err"]]          # numpy float64 arrays
```

## Catalogues used (exact tables and columns)

| set | catalogue | VizieR table | columns read |
|---|---|---|---|
| periodic | Chen et al. 2020, ApJS 249, 18, "ZTF catalog of periodic variable stars" | `J/ApJS/249/18/table2` (781,602 rows) | `ID, Seq, RAJ2000, DEJ2000, Per, R21, phi21, T0, gmag, rmag, Per-g, Per-r, Ng, Nr, R21-g, R21-r, phi21-g, phi21-r, R2-g, R2-r, gAmp, rAmp, log(FAP-g), log(FAP-r), Type, Dmin-g, Dmin-r` |
| (exclusion) | Chen et al. 2020 suspected variables | `J/ApJS/249/18/table3` | position only (CDS XMatch) |
| VSX | AAVSO VSX, VizieR version 2026-10-18 | `B/vsx/vsx` | `OID, Name, Type, Period, Epoch, max, min, n_max`, plus XMatch `angDist` |
| qso | SDSS DR16Q, Lyke et al. 2020 | `VII/289/dr16q` | `recno, SDSS, RAJ2000, DEJ2000, z, r_z, umag, gmag, rmag, imag, zmag, Extr, PBAL, iMAG, MatchG, Plx, e_Plx, pmRA, e_pmRA, pmDE, e_pmDE, SNR`. Filter: `QSO` (= IS_QSO_FINAL). `gmag`, `imag` and `iMAG` must be double-quoted in ADQL because they collide with `Gmag` and `imag`/`iMAG`. |
| const | Ivezić et al. 2007, AJ 134, 973, Stripe 82 Standard Star Catalog v2.6 | `J/AJ/134/973/stdcat` | `recno, RAJ2000, DEJ2000, Nep, Ar, umag, Ng, gmag, e_gmag, s_gmag, gchi2, Nr, rmag, e_rmag, s_rmag, rchi2, Ni, imag, e_imag, s_imag, ichi2, zmag` |
| oids | IRSA ZTF objects table | IRSA TAP `ztf_objects_dr24` | `oid, ra, dec, fid, field, ccdid, qid, ngoodobs, nobs, medianmag` |
| light curves | IRSA ZTF light-curve API | `nph_light_curves`, `COLLECTION=ztf_dr24`, `FORMAT=csv` | `oid, hjd, mjd, mag, magerr, catflags, filtercode, ra, dec, field, ccdid, qid` |

Chen `Type` values map to `class_label` as follows: `EW`→EW, `EA`→EA, `RR`→RRab, `RRc`→RRc,
`CEP`→Cep-I (classical/DCEP), `CEPII`→Cep-II, `DSCT`→DSCT, `BYDra`→BYDra, `RSCVN`→RSCVn, `SR`→SR,
`Mira`→Mira. The `chen_class` column keeps the raw string.

## Selection

Everything is seeded (`SEED = 20261022`) and deterministic given the cached catalogue responses.

**Periodic (Chen+2020).**
1. Server-side cuts: `rmag BETWEEN 13.5 AND 18.5 AND Nr >= 30` (Nr = Chen-era r detections). The cut
   leaves 238,512 EW; 37,761 EA; 24,083 RRab; 10,663 RRc; 784 Cep-I; 268 Cep-II; 13,537 DSCT;
   75,861 BYDra; 69,985 RSCVn; 90,329 SR; 7,927 Mira.
2. Each class is thinned server-side to about 6000 stars with `MOD(Seq, k) = 0`. k is 40, 7, 5, 2, 1, 1, 3, 13,
   12, 16, 2 in the class order above. Seq runs with RA, so this is a uniform sky thinning. The pool
   is 48,507 stars.
3. The whole pool is cross-matched to VSX (CDS XMatch, 3″, nearest kept), and every match is classified
   as an *independent* VSX period or a *copy of Chen* (next section).
4. The sky is split into 48 equal-area cells: six dec bands equal in sin δ over −30°…+90°, times eight
   45° RA bins. Within a cell, stars are ranked by Chen-era detections `Ng + Nr`; this is the
   "prefer many epochs" step.
5. 106 targets per class, round-robin over cells (best remaining star of each non-empty cell, cells in
   random order each pass):
   * **tier `vsx_indep`**: 64 (60%) drawn first from stars that have an independent VSX period;
   * **tier `open`**: the remaining 42 drawn from the rest of the pool, regardless of VSX.

   The `sel_tier` column records the tier. The selection never looks at whether Chen and VSX
   *agree*, only at whether an independent VSX period *exists*. So the agreement statistics below
   are not biased by construction. The tier-1 stars do lean toward stars that other surveys also
   catalogued (CSS, ASAS-SN, LINEAR, PS1, ...), which are on average larger-amplitude.

**Quasars (DR16Q).** `QSO = 1 AND rmag BETWEEN 15 AND 19.5 AND DEJ2000 > -28` (SDSS PSF r, not
extinction-corrected), thinned with `MOD(recno, 20) = 0`, giving 5671 objects. Then:
* `z >= 0.3`, to avoid host-dominated low-z AGN;
* drop Gaia-matched objects with |ϖ/σϖ| > 4 or proper-motion significance > 4 (stellar contaminants);
* drop any object within 3″ of a Chen periodic variable (21 removed);
* drop VSX matches whose type is not AGN-like, i.e. type contains none of QSO/AGN/BLLAC/BLAZAR/GAL
  (4 removed).

This leaves 5394 objects. 212 are drawn at random, round-robin over the 48 sky cells × 3 r-mag bins
(<18, 18–18.8, >18.8), so bright quasars are not swamped by the faint majority.

**Constant stars (Stripe 82 standards).** `rmag BETWEEN 14 AND 18.5 AND Nr >= 10 AND rchi2 < 1.5 AND
gchi2 < 1.5 AND ichi2 < 1.5`. These are stricter than the catalogue's own χ² < 3 non-variability
criterion. Thinned with `MOD(recno, 10) = 0`, giving 7092 stars. Any star within 3″ of a VSX entry (35),
a Chen periodic variable (0) or a Chen suspected variable (0) is dropped, leaving 7057. 212 are drawn
at random, round-robin over 10° RA bins along the stripe × 3 r-mag bins (<15.5, 15.5–17, >17), so
the magnitude distribution is roughly flat.

`source_id` is stable and derived from catalogue identifiers: `CHEN_<Chen ID>`, `DR16Q_J<SDSS name>`,
`S82STD_J<RA><Dec>` (degrees, 5 decimals).

### "Independent" VSX periods

VSX ingested Chen+2020. In the 48.5k pool, 48,443 stars (99.9%) have a VSX match, but most of these
are "ZTF J…" entries created from Chen. Many older entries (LINEAR, Gaia DR2, PS1, CSS, GCVS names)
were also *revised* with Chen's ephemeris. A VSX period is flagged `vsx_copy_of_chen` when any of
these holds:
* the VSX name starts with "ZTF";
* the VSX period equals Chen's `Per`, `Per-g` or `Per-r` (or ×2 or ×0.5 of one of them) to
  |ΔP|/P < 3×10⁻⁷. Among non-ZTF names in the pool, the distribution of the best relative
  difference has a sharp spike below 10⁻⁸ (3003 stars, 92% with Chen's exact epoch), then a clean
  gap. Genuine independent determinations spread over 10⁻⁶…10⁻³;
* the VSX `Epoch` equals Chen's `T0` + 2400000.5 to 2×10⁻³ d (ephemeris copied).

`vsx_period_independent` is true when a VSX period exists and is not flagged. The surviving
independent periods come mostly from CSS (219 of the final 768), ASAS-SN (168), GCVS-named stars
(69), PS1 (58), LINEAR (36), OGLE (23) and NSVS (22). This is a heuristic: a revised entry that kept
a non-ZTF name, got a re-rounded period and a different epoch would slip through.

## Light-curve retrieval and cleaning

1. **oid lookup**: an IRSA TAP `TAP_UPLOAD` cone join (radius 0.0004° = 1.44″) of all targets against
   `ztf_objects_dr24`, in 4 chunks of ≤ 400. It returned 8764 objects for 1586/1590 targets. This is
   the same lookup the light-curve API performs internally for `POS=CIRCLE ra dec 0.0004`, batched.
   This was checked: for the 84 sources first fetched positionally, the oid sets match.
2. **Light curves**: one API call per source with all its oids (`ID=…&ID=…&FORMAT=csv&COLLECTION=ztf_dr24`).
   The 4 sources without objects were fetched positionally (`POS=CIRCLE ra dec 0.0004&BANDNAME=g,r,i`),
   and all 4 came back empty. Requests used ≤ 6 workers (4 for the ID phase), retries with exponential backoff,
   and one cached file per response. There were 0 failures.
3. **Cleaning**, per source and per band (`zg`→g, `zr`→r, `zi`→i):
   * keep `catflags == 0`, finite `mag` and `magerr`, and `magerr > 0`;
   * keep the **single oid with the most good detections** (ties go to the oid nearest the target).
     Other oids, from other fields or CCD quadrants, are not merged because they carry different
     zero points. `n_det_all_oids` records the total available; the kept oid holds a median 86% of it;
   * drop a band with < 5 good points;
   * **drop the source if its best band has < 50 good points**.
   * No sigma clipping, no zero-point or colour corrections, no de-duplication across oids.

## Counts

Sources per class: targeted, kept, and with each band present.

| set | class | targeted | kept | with g | with r | with i | median n_det g / r / i | median catalogue r |
|---|---|---|---|---|---|---|---|---|
| periodic | EW | 106 | 105 | 105 | 105 | 92 | 521 / 878 / 132 | 15.75 |
| periodic | EA | 106 | 106 | 106 | 106 | 86 | 581 / 947 / 136 | 15.46 |
| periodic | RRab | 106 | 106 | 106 | 106 | 98 | 497 / 802 / 133 | 16.65 |
| periodic | RRc | 106 | 105 | 105 | 105 | 91 | 525 / 843 / 119 | 16.47 |
| periodic | Cep-I | 106 | 103 | 103 | 103 | 86 | 478 / 970 / 45 | 14.56 |
| periodic | Cep-II | 106 | 105 | 105 | 105 | 83 | 494 / 860 / 110 | 15.60 |
| periodic | DSCT | 106 | 106 | 106 | 106 | 93 | 511 / 864 / 124 | 15.61 |
| periodic | BYDra | 106 | 104 | 104 | 104 | 85 | 590 / 1001 / 134 | 15.40 |
| periodic | RSCVn | 106 | 103 | 103 | 103 | 87 | 543 / 919 / 143 | 15.47 |
| periodic | SR | 106 | 106 | 106 | 106 | 62 | 596 / 1003 / 105 | 14.27 |
| periodic | Mira | 106 | 106 | 106 | 106 | 47 | 413 / 809 / 79 | 15.05 |
| qso | QSO | 212 | 195 | 194 | 195 | 170 | 417 / 632 / 112 | 18.60 |
| const | CONST | 212 | 208 | 208 | 208 | 172 | 429 / 461 / 127 | 16.41 |
| **total** | | **1590** | **1558** | 1557 | 1558 | 1252 | | |

Of the kept periodic stars, 697 are tier `vsx_indep` and 458 tier `open`. Chen periods span
0.045 d (DSCT) to 505 d (Mira). Periodic dec spans −20.7° to +78.6°, quasars −9.4° to +66.5°, and
constant stars −1.24° to +1.24° (Stripe 82, RA 300°–60°).

Dropped targets (32):

| set | no ZTF object within 1.44″ | no point with catflags == 0 | best band < 50 good points |
|---|---|---|---|
| periodic | 0 | 10 | 1 |
| qso | 1 | 1 | 15 |
| const | 3 | 0 | 1 |

Epochs and baseline per band (`n_det` = good detections of the kept oid; baseline = last − first MJD):

| set | band | rows | median n_det | 10th–90th pct n_det | median baseline (d) |
|---|---|---|---|---|---|
| ALL | g | 1557 | 470 | 264 – 1046 | 2723 |
| ALL | r | 1558 | 803 | 372 – 1383 | 2722 |
| ALL | i | 1252 | 116 | 33 – 244 | 2190 |
| periodic | g | 1155 | 512 | 294 – 1108 | 2743 |
| periodic | r | 1155 | 894 | 439 – 1467 | 2732 |
| periodic | i | 910 | 110 | 31 – 254 | 2003 |
| qso | g | 194 | 417 | 77 – 947 | 2698 |
| qso | r | 195 | 632 | 127 – 1228 | 2704 |
| qso | i | 170 | 112 | 51 – 253 | 2194 |
| const | g | 208 | 428 | 72 – 489 | 2677 |
| const | r | 208 | 461 | 79 – 570 | 2680 |
| const | i | 172 | 126 | 57 – 178 | 2297 |

The noise level of the nulls, as median robust σ (1.4826·MAD) in r, is 0.016 mag for the constant
stars and 0.10 mag for the quasars (variability plus fainter magnitudes). Periodic stars sit at
0.12 mag. Constant stars have a median r-band reduced χ² of 1.42 about the weighted mean, so ZTF
errors are slightly underestimated or there are systematics.

## Chen vs VSX period agreement

The ratio is VSX / Chen. "1×" means within 1%; "2×" means the VSX period is twice Chen's (within 1%);
"0.5×" means half. "1×@5%" is the looser tolerance, which matters for long-period variables.

**Final sample, independent VSX periods only** (768 of the 1155 periodic stars):

| class | n | 1× | 2× | 0.5× | other | 1×@5% |
|---|---|---|---|---|---|---|
| EW | 73 | 63 | 0 | 4 | 6 | 63 |
| EA | 66 | 61 | 3 | 1 | 1 | 62 |
| RRab | 93 | 93 | 0 | 0 | 0 | 93 |
| RRc | 83 | 67 | 3 | 0 | 13 | 67 |
| Cep-I | 66 | 63 | 3 | 0 | 0 | 63 |
| Cep-II | 66 | 56 | 2 | 1 | 7 | 56 |
| DSCT | 64 | 58 | 2 | 0 | 4 | 60 |
| BYDra | 63 | 38 | 7 | 1 | 17 | 42 |
| RSCVn | 61 | 33 | 17 | 0 | 11 | 37 |
| SR | 64 | 9 | 0 | 0 | 55 | 26 |
| Mira | 69 | 10 | 0 | 1 | 58 | 40 |
| **all** | **768** | **551 (71.7%)** | **37 (4.8%)** | **8 (1.0%)** | **172 (22.4%)** | 609 (79.3%) |
| all except SR/Mira | 635 | 532 (83.8%) | 37 (5.8%) | 7 (1.1%) | 59 (9.3%) | |

**Any VSX period, copies included** (1145 of the 1155 stars have a VSX match with a period; 377 of
these are copies of Chen): 1× 914 (79.8%), 2× 41, 0.5× 10, other 180. These figures are inflated by the copies.

**Whole 48.5k selection pool, independent VSX periods only** (10,502 stars, dominated by RR Lyrae):
1× 8643 (82.3%), 2× 158 (1.5%), 0.5× 54 (0.5%), other 1647 (15.7%). Without SR/Mira (9186 stars):
1× 91.9%, 2× 1.7%, 0.5× 0.5%, other 5.9%. Per-class pool numbers are in `selection_stats.json`.

What the discrepancies are:
* **RSCVn/BYDra 2×** (24): VSX classifies these as EW/EB/ELL binaries at twice Chen's period. Chen's
  "rotational" label or period is probably wrong for these.
* **EW 0.5×** (4): VSX lists them as RR/RRc at half the period, the classic EW-vs-RRc ambiguity.
* **RRc "other"** (13): ratios such as 0.74, 1.29, 1.36, 1.44 and 1.57 are mostly ±1 c/d daily aliases,
  from either Chen or the VSX source (often CSS).
* **SR/Mira**: Chen's long periods come from roughly the first 1–1.5 yr of ZTF, i.e. 1–2 cycles. Mira
  ratios have a median of 0.999 but a ±3–15% spread, and some Chen LPV periods are round numbers
  (334.0, 450.0, 490.0 d). SRs are only semi-regular. Treat both classes' labels as approximate.

For high-confidence period labels, use `vsx_period_independent & (vsx_period_relation == "1x")`
(551 stars). Rows where `vsx_period_relation` is "2x" or "0.5x" are good tests of harmonic-aware
scoring.

## Columns (`ztf_validation.parquet`)

The core columns come first, in the requested order:

| column | type | meaning |
|---|---|---|
| `source_id` | str | Stable id (see above). |
| `set` | str | `periodic` / `qso` / `const`. |
| `chen_class` | str | Raw Chen `Type`; null for the nulls. |
| `chen_period` | float | Chen adopted period `Per` (d). For eclipsing binaries this is the orbital period. |
| `vsx_name`, `vsx_type`, `vsx_period` | str, str, float | Nearest VSX entry within 3″; null if none. |
| `ra`, `dec` | float | Catalogue position (deg, J2000). |
| `band` | str | `g`, `r`, `i` (ZTF zg/zr/zi). |
| `oid` | int64 | ZTF DR24 object id of the kept oid. |
| `n_det` | int | Good detections. |
| `baseline` | float | Last − first `mjd` (d). |
| `mjd` | list<float64> | Observation MJD as given by IRSA, sorted ascending. |
| `mag`, `mag_err` | list<float64> | PSF-fit magnitude and its error (`magerr`). |
| `hmjd` | list<float64> | **Heliocentric** time, IRSA `hjd` − 2400000.5. Use this for period searches. The light-time term is ±8.3 min, which is ~0.1 cycle for δ Sct stars. Chen's `T0` is on this scale. |

Further columns:

| group | columns |
|---|---|
| labels | `class_label` (harmonised: EW, EA, RRab, RRc, Cep-I, Cep-II, DSCT, BYDra, RSCVn, SR, Mira, QSO, CONST); `sel_tier` (`vsx_indep` / `open` / `qso` / `const`) |
| VSX | `vsx_period_independent`, `vsx_copy_of_chen`, `vsx_period_relation` (1x / 2x / 0.5x / other at 1%), `vsx_sep_arcsec`, `vsx_oid`, `vsx_epoch_hjd`, `vsx_band`, `vsx_max`, `vsx_min` |
| per-band diagnostics | `median_mag`; `cat_mag` (catalogue mean mag in that band: Chen g/r, SDSS g/r/i); `mag_offset` = median − cat; `mag_std_robust`; `chi2_red_const` (reduced χ² about the weighted mean); `oid_sep_arcsec` (median detection position vs target); `n_oids_band`; `n_det_all_oids`; `field`, `ccdid`, `qid` of the kept oid |
| Chen | `chen_id, chen_seq, chen_t0_hmjd, chen_gmag, chen_rmag, chen_per_g, chen_per_r, chen_ng, chen_nr, chen_r21(_g/_r), chen_phi21(_g/_r), chen_r2_g, chen_r2_r, chen_amp_g, chen_amp_r, chen_logfap_g, chen_logfap_r, chen_dmin_g, chen_dmin_r` |
| DR16Q | `qso_sdss_name, qso_z, qso_z_source, qso_umag … qso_zmag, qso_ext_r, qso_pbal, qso_Mi_z2, qso_spec_snr, qso_vizier_recno` |
| Stripe 82 | `s82_nep, s82_ar, s82_{u,g,r,i,z}mag, s82_e_{g,r,i}mag, s82_s_{g,r,i}mag, s82_{g,r,i}chi2, s82_n{g,r,i}, s82_vizier_recno` |

## Reproducing

Run from the repository root with its venv. Every script takes its paths as arguments;
use `-I` because the downloaded files are untrusted data.

```bash
PY=.venv/Scripts/python.exe
$PY -I data_scripts/ztf_01_select_targets.py data/ztf                     # ~1 min; offline if catalogs/ is cached
$PY -u -I data_scripts/ztf_02_download_lightcurves.py data/ztf/targets.csv data/ztf/raw \
        data/ztf/download_manifest.jsonl --workers 4                       # ~40 min; resumable
$PY -I data_scripts/ztf_03_build_dataset.py data/ztf/targets.csv data/ztf/raw data/ztf \
        data/ztf/selection_stats.json                                      # ~30 s
```

The download was run detached with PowerShell `Start-Process`, logging to `download2.log`. Re-running
it skips every cached `raw/` file.

## Caveats

* **Label noise.** Chen's classes and periods come from early ZTF data (DR2) and are not ground truth.
  See the agreement section: RSCVn/BYDra versus binaries at 2×, EW/RRc half-period swaps, RRc daily
  aliases, and imprecise LPV periods. The DR24 light curves have about 5× more epochs and about a 7.5 yr
  baseline, so a model may legitimately find a *better* period than the label.
* **The independence flag is heuristic** (see above). The `open` tier has independent VSX periods
  only when they happen to exist.
* **Selection bias.** The sample prefers many-epoch stars, i.e. ZTF field overlaps and high-cadence fields
  (median r n_det about 900 for periodic stars), and the `vsx_indep` tier prefers stars catalogued by other
  surveys. Classes are balanced (~100 each), so the class priors are not the sky's.
* **Single oid per band.** Merging a star's oids across fields would add a median ~16% more points
  but needs per-field zero-point offsets. That is left to the user, and `n_det_all_oids` shows what is available.
* **Fully flagged stars.** 10 periodic targets have essentially every epoch flagged with catflags
  bit 12 (4096, often together with bit 15, i.e. 36864), so the `catflags == 0` rule drops them.
  Some are in Orion or Cygnus star-forming regions, others at high latitude. Overall `catflags == 0`
  keeps 87.8% of the 4.07 M raw epochs; bit 15 (32768) alone flags 11%. The median source loses 10%
  of its epochs (90th percentile: 18%).
* **Proper motion.** The Stripe 82 positions are at SDSS epochs (~2000–2005). 3 constant stars have no
  ZTF object within 1.44″, and 4 kept ones sit 1.1–1.7″ from it, probably high-proper-motion stars.
  Their magnitude offsets are < 0.25 mag, so they are the right objects.
* **Identity checks.** 32 rows have |`mag_offset`| > 1 mag. 29 are Mira rows: a 2–5 mag amplitude means
  the median and Chen's mean differ, and Chen's mean comes from a different time window. The other 3
  rows belong to 2 quasars. Only 11 rows have `oid_sep_arcsec` > 1″, all from the 4 proper-motion
  constant stars. Filter on these columns if you need extra safety.
* **Quasars are faint.** The median r is 18.6, and 15 of 212 had fewer than 50 good points. Quasars are
  stochastically variable (red-noise "nulls"), and the constant stars are the white-noise-like nulls.
  ZTF errors on constant stars are slightly underestimated (median reduced χ² 1.4).
* **ZTF i band** is sparse: median 116 points, present for 80% of sources. Miras and SRs have the least i coverage.
* **IRSA API.** IRSA recommends its HATS parquet catalogue for more than ~1000 light curves. A positional
  API call cost 20–60 s per source, almost all of it object lookup. The first run (`download.log`, 84 sources)
  was therefore stopped, and the lookup was batched through IRSA TAP, after which the ID-based calls took
  about 1–10 s each. The result is equivalent, as verified on the 84 positional files.
