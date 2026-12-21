# OGLE V/I validation set (real data)

This is a real-data validation set for the neural periodogram, the sibling of `../ztf/`. It holds
OGLE-IV **I and V** light curves of **1200 periodic variables** from 12 classes, 100 per class,
spread over the Galactic bulge (BLG), the Galactic disk (GD), the Magellanic Clouds (LMC, SMC) and
OGLE's all-Galaxy anomalous-Cepheid list (GAL). The period labels are the **OGLE Collection of Variable
Stars (OCVS) catalogue periods**. These are human-curated and are the reference values.

**No aperiodic nulls.** varchive's OGLE holdings are the OCVS only, and they contain no quasar or
other non-periodic sample. OGLE's MQS page (Kozłowski et al.) serves tables and spectra, but its light
curves are not in varchive, and this build does not download anything. So every row has `set == "periodic"`.
For real nulls, use the ZTF set's quasars and constant stars.

* Built 2026-10-22, **entirely from the user's `varchive` project, used strictly read-only**. Nothing was
  downloaded from OGLE for this build. varchive mirrored the OGLE-IV OCVS tree (51 photometry tarballs)
  and ingested it on 2026-08-25. It parsed the catalogue periods on 2026-09-15.
* Provenance, all read and never written:
  * periods: `C:\Users\thari\Documents\GitHub\varchive\staging\ogle\ogle_periods.parquet` (796,683 stars, 84 tables);
  * per-unit summaries: `...\varchive\staging\ogle\sources\*.parquet` (2,159,974 (star, band, series) units, 866 chunks);
  * duplicate arbitration: `...\varchive\staging\ogle\arbitration.parquet`;
  * light curves: `//laughtale56/Local Backups/varchive/staging_archive/ogle/curves/<chunk>.parquet`
    (same file name as the sources chunk);
  * column definitions: the OGLE `README` files varchive mirrored under
    `//laughtale56/Local Backups/varchive/downloads/ogle_meta/<field>/<class>/README`.
* Scripts: `../../data_scripts/ogle_0*.py`. See [Reproducing](#reproducing).

## Files

| file | content |
|---|---|
| `ogle_validation.parquet` | **The dataset.** Long format, one row per (source, band). 2296 rows (1200 I + 1096 V), 1200 sources, 13.5 MB, zstd. |
| `ogle_validation_summary.json` | Machine-readable version of the tables below, the cleaning counts, and the full selection statistics. |
| `targets.csv` | The 1200 selected targets, one row per source, with every catalogue/summary column and the varchive chunk holding each band. All 1200 survived the build. |
| `selection_stats.json` | Pool sizes after each cut per class × field, allocations, label-conflict exclusions. |
| `cache/` | The selected stars' rows extracted from the 270 varchive curve chunks that hold them (18 MB, zstd Parquet, same file names). A re-build reads only this. |
| `extract_manifest.jsonl` | One JSON line per chunk read from the NAS: bytes, rows read and kept, units found, seconds, UTC time. |
| `extract.log`, `extract.err.log`, `build.log` | Run logs (the error log is empty). |

Load it like this:

```python
import pandas as pd
df = pd.read_parquet("data/ogle/ogle_validation.parquet")
r = df[(df.class_label == "RRab") & (df.band == "I")]
t, m, e = r.iloc[0][["time", "mag", "mag_err"]]          # numpy float64 arrays; t = BJD_TDB (full JD)
```

## Catalogues used

All catalogues are OGLE-IV OCVS (`https://www.astrouw.edu.pl/ogle/ogle4/OCVS/`, mirrored by varchive).
`period` is varchive's `ogle_period`. That is the value of the column named in `period_source`, which
records the file and the README's column name.

| class_label | OCVS tables (field/class/file) | period column (README name) | reference (from the READMEs) |
|---|---|---|---|
| RRab | `{blg,gd,lmc,smc}/rrlyr/RRab.dat` | `Period` | Soszyński et al. 2014 AcA 64, 177; 2016 AcA 66, 131; 2019 AcA 69, 321 |
| RRc | `{blg,gd,lmc,smc}/rrlyr/RRc.dat` | `Period` | same |
| DCEP_F | `{blg,gd,lmc,smc}/cep/cepF.dat` (single-mode fundamental only) | `Period` | Soszyński et al. 2015 AcA 65, 297; Udalski et al. 2018 AcA 68, 315; Soszyński et al. 2017 AcA 67, 297; 2020 AcA 70, 101 |
| DCEP_1O | `{blg,gd,lmc,smc}/cep/cep1O.dat` (single-mode first overtone only) | `Period` | same |
| T2CEP | `{blg,gd,lmc,smc}/t2cep/t2cep.dat` | `Period` | Soszyński et al. 2018 AcA 68, 89; 2017; Udalski et al. 2018; Soszyński et al. 2020 |
| ACEP | `{gal,lmc,smc}/acep/acepF.dat` + `acep1O.dat` | `Period` | Soszyński et al. 2015 AcA 65, 233; 2017 AcA 67, 103; 2020 AcA 70, 101 |
| DSCT | `{blg,gd,lmc,smc}/dsct/dsct.dat` | `Primary period` (dominant mode) | Pietrukowicz et al. 2020 AcA 70, 241; Soszyński et al. 2021 AcA 71, 189; 2022 AcA 72, 245; 2023 AcA 73, 105 |
| ECL_C | `{blg,lmc,smc}/ecl/ecl.dat`, ident subtype `C` (contact) | `Orbital period` | Soszyński et al. 2016 AcA 66, 405 (BLG); Głowacki et al. 2025 (LMC/SMC) |
| ECL_D | `{blg,lmc,smc}/ecl/ecl.dat`, ident subtype `NC` (non-contact: detached and semi-detached) | `Orbital period` | same |
| ELL | `{blg,lmc,smc}/ecl/ell.dat` | `Orbital period` | same |
| MIRA | `{blg,gd}/lpv/Miras.dat` | `Primary period` | Iwanek et al. 2022 ApJS (arXiv:2203.16552) |
| ROT | `blg/rot/rot.dat` | `Primary period` | Iwanek et al. 2024 ("Over 18 000 rotating variables toward the Galactic bulge") |

Two requested classes are **not included**:
* **SRV (semi-regular variables).** OGLE-IV OCVS publishes no SRV catalogue; its LPV directories hold
  Miras only. The SRVs (and OSARGs) are in the OGLE-III LPV catalogues (Soszyński et al. 2009/2011/2013),
  which varchive did not ingest. For the same reason there are no LMC/SMC Miras.
* **QSO.** See above.

Excluded on purpose: RRd/aRRd, multi-mode Cepheids (`cepF1O`, `cep1O2O`, ...), heartbeat stars, CBO,
transits, CVs, M54 and BLAPs. 483 `ecl.dat` stars are dropped because their subtype is not C/NC:
20 are CVs, and 463 have no varchive photometry unit, so they have no subtype.

## Selection

Everything is seeded (`SEED = 20261022`) and deterministic given the varchive tables. A re-run reproduced
`targets.csv` byte for byte.

1. **Class.** Map each catalogue table to a class (table above). Keep stars with a finite, positive period.
   ECL stars are split by the subtype that varchive carries from `ident.dat`: `C` gives ECL_C, `NC` gives ECL_D.
2. **One photometric series per star: OGLE-IV.** A star is eligible when its OGLE-IV (`series == "iv"`)
   I-band unit has **≥ 50 detections**. Its V curve is the OGLE-IV V unit of the same star, when one exists.
   OGLE-II/III photometry is never used or merged, because it has independent zero points. Where it
   exists, its size is recorded in `n_det_ogle3_band` / `n_det_ogle2_band`. That applies to 78 I and 74 V
   rows, all in BLG. For the 587 units that OGLE publishes twice (`blg/ecl` and `blg/short_period_ecl`),
   the unit is the winner recorded in varchive's `arbitration.parquet`.
3. **Label conflicts.** Each eligible star is cross-matched (1″) against every OCVS entry of every
   collection. The star is dropped if a *different* entry of a *different* class sits within 1″. This drops
   1,335 stars. The main pairs are ELL × heartbeat star (858), BLG RR Lyrae × the M54 catalogue (140; these
   are mostly the same stars listed twice, so this step is conservative there), ECL_D × heartbeat (105), and
   ROT ↔ ECL/ELL (75 stars, counting both sides). Same-class neighbours were kept (56 in the pool), and none was selected.
4. **Allocation.** 100 per class, split equally over the fields that carry the class: 25 × BLG/GD/LMC/SMC,
   or 34/33/33 for three fields, 50/50 for MIRA and 100 BLG for ROT. A share is capped by the pool, with
   leftovers going to larger pools. No cap was hit.
5. **Within a field**, picks go round-robin over fixed-size sky cells. A pass takes a random star from each
   non-empty cell, with the cells in random order each pass. BLG uses 2°×2° cells in (l, b), GD 10°×4°,
   GAL 30°×10°, LMC 1°×1° and SMC 0.5°×0.5° in (RA·cos δ₀, Dec). There are two tiers, recorded in `sel_tier`:
   * **`with_v`**: 70% of each field's share, drawn from stars whose OGLE-IV V unit has ≥ 10 detections;
   * **`open`**: the rest, drawn from all remaining eligible stars, so V may be absent or sparse.

   The final split is 848 `with_v` and 352 `open`. Within a cell the pick is random, with no preference
   for many epochs and no magnitude cut. The class-median I magnitude runs from 13.0 (MIRA) to 17.9 (DSCT).

Pool sizes, eligible after each cut (all fields of a class summed; per-field numbers are in `selection_stats.json`):

| class | catalogue | OGLE-IV I ≥ 50 | no label conflict | with_v tier |
|---|---|---|---|---|
| RRab | 92,150 | 89,092 | 88,962 | 52,394 |
| RRc | 32,976 | 31,992 | 31,960 | 19,704 |
| DCEP_F | 6,443 | 6,149 | 6,144 | 5,069 |
| DCEP_1O | 4,157 | 4,016 | 4,010 | 3,507 |
| T2CEP | 1,985 | 1,919 | 1,904 | 1,043 |
| ACEP | 389 | 378 | 378 | 258 |
| DSCT | 42,648 | 41,804 | 41,786 | 30,281 |
| ECL_C | 89,293 | 87,041 | 87,025 | 71,590 |
| ECL_D | 403,345 | 393,250 | 393,052 | 332,229 |
| ELL | 32,834 | 31,911 | 31,035 | 28,866 |
| MIRA | 65,981 | 62,138 | 62,138 | 12,205 |
| ROT | 18,443 | 18,443 | 18,404 | 17,504 |

## Light-curve extraction and cleaning

1. **Extraction** (`ogle_02`). The 270 varchive curve chunks holding the selected (star, band) units
   (7.0 GB on the NAS) were each opened once, read-only, as file objects, with only the needed columns.
   The run was sequential and took 169 s. The rows of the 2300 selected OGLE-IV units were kept in `cache/`.
   All 2300 units were found (0 missing).
2. **Cleaning** (`ogle_03`), per source and band:
   * keep `detected` epochs with finite time, mag and mag_err, `mag_err > 0` and `0 < mag < 30`. This
     removed 0 epochs, because OGLE publishes detections only;
   * keep epochs inside the OGLE-IV window (BJD_TDB 2455197.5–2461335.5). This removed 0. Some published
     files in the pool carry a placeholder epoch at HJD−2450000 = 0, but none was selected;
   * drop exact duplicate (time, mag, err) rows: 43 epochs, in 1 unit;
   * drop V when it has < 5 points (4 V curves dropped), and drop the source when I has < 50. No source
     was dropped, because the eligibility cut already applied the I threshold on the catalogue counts;
   * no sigma clipping, no error rescaling, no zero-point or colour corrections.

## Time system

* **`time` is BJD_TDB (full Julian Date, days)**, taken from varchive's `bjd_tdb`. OGLE publishes HJD, and
  its time origin varies *per file*: most files are HJD−2450000, but e.g. the LMC/SMC ECL files and some
  `gd/cep` members are full HJD. varchive resolved the origin per file and converted to BJD_TDB. Use
  `time` for period searches.
* **`hjd`** holds OGLE's published HJD values, normalised here to full JD (2450000 is added where the file
  used the offset form). OGLE's HJD is UTC-based.
* Check: `time − hjd` is 64.6–73.1 s for every row, with a median of 67.1 s. This is what TDB−UTC
  (66.2–69.2 s over 2010–2024, through the leap seconds of 2012, 2015 and 2016) plus the few-second
  barycentric-vs-heliocentric light-time difference predicts. A constant 67 s offset is 0.024 cycle for
  the shortest δ Scuti period here (0.033 d). It does not affect period searches, but compare epochs on
  one scale.
* `t0_bjd_tdb` (OGLE's epoch of maximum, minimum or primary eclipse, see `t0_kind`) is on the same
  BJD_TDB scale. Miras and ROT have no epoch in their tables.
* Epochs span BJD_TDB 2455260.6–2460461.9 (2010-03-05 to 2024-05-31).

## Period conventions (read before scoring)

* **Pulsators** (RR Lyrae, Cepheids, T2CEP, ACEP, DSCT): `period` is the pulsation period. DCEP_F and
  DCEP_1O are pure single-mode fundamental and first-overtone Cepheids. DSCT is the *primary*
  (dominant) period; 13 multi-mode DSCT also carry `period_2` (and some `period_3`).
* **Eclipsing and ellipsoidal binaries: `period` is the ORBITAL period** (`period_kind == "orbital"`).
  Contact binaries and ellipsoidals have two nearly equal minima per orbit, so a single-harmonic
  periodogram peaks at **P/2**. Measured on these curves, a 3-harmonic fold at P/2 reaches ≥ 90% of the
  R² of a 6-harmonic fold at P for **100% of ECL_C, 78% of ELL and 54% of ECL_D**. The rate is 0% for
  RR Lyrae, Cepheids, T2CEP, ACEP and DSCT, 8% for MIRA and 2% for ROT. Score binaries harmonic-aware: P/2 is the expected photometric answer for
  ECL_C/ELL.
* **MIRA: `period` is OGLE's "Primary period"** (`period_kind == "primary"`; Miras.dat has only this one
  period column). The same applies to **ROT** (rot.dat "Primary period" of the spot modulation).
* **T2CEP RV Tau stars** (19 rows, P = 21–44 d): a fold at P/2 does not work (median R² 0.02), and folding
  at 2P with 12 harmonics improves R² by a median of only 0.008. So the catalogue period behaves as the
  basic repeating cycle on these curves.
* **Label sanity** (`fourier_r2_I`, the weighted R² of a 6-harmonic Fourier fit to I at the catalogue
  period; a diagnostic, not a cut): the catalogue period fits better than any of 5 nearby off-peak
  frequencies (shifted 3–10 frequency-resolution elements) for 97% of stars. The figure is 100% for
  RR Lyrae, Cepheids, ACEP, T2CEP and ECL_C, 98–99% for ELL, ECL_D and DSCT, 95% for ROT, and 74% for MIRA.
  Miras span few cycles, so a nearby frequency fits a smooth curve almost as well.

## Counts

Sources per class: targeted and kept, sources per field, rows per band. "median n_det" uses the rows of
that band.

| class | targeted | kept | BLG | GD | LMC | SMC | GAL | with I | with V | median n_det I / V | period range (d) | median fourier_r2_I |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RRab | 100 | 100 | 25 | 25 | 25 | 25 | 0 | 100 | 86 | 150 / 13 | 0.4048 - 0.7349 | 0.926 |
| RRc | 100 | 100 | 25 | 25 | 25 | 25 | 0 | 100 | 90 | 197 / 15 | 0.2347 - 0.4614 | 0.895 |
| DCEP_F | 100 | 100 | 25 | 25 | 25 | 25 | 0 | 100 | 87 | 417 / 30 | 0.9723 - 78.14 | 0.993 |
| DCEP_1O | 100 | 100 | 25 | 25 | 25 | 25 | 0 | 100 | 93 | 446 / 32 | 0.2536 - 5.675 | 0.977 |
| T2CEP | 100 | 100 | 25 | 25 | 25 | 25 | 0 | 100 | 92 | 509 / 34 | 1.066 - 44.12 | 0.965 |
| ACEP | 100 | 100 | 0 | 0 | 34 | 33 | 33 | 100 | 92 | 440 / 34 | 0.3671 - 2.495 | 0.984 |
| DSCT | 100 | 100 | 25 | 25 | 25 | 25 | 0 | 100 | 91 | 315 / 16 | 0.0328 - 0.1804 | 0.671 |
| ECL_C | 100 | 100 | 34 | 0 | 33 | 33 | 0 | 100 | 98 | 350 / 19 | 0.1985 - 11.1 | 0.906 |
| ECL_D | 100 | 100 | 34 | 0 | 33 | 33 | 0 | 100 | 99 | 366 / 18 | 0.168 - 105.4 | 0.709 |
| ELL | 100 | 100 | 34 | 0 | 33 | 33 | 0 | 100 | 99 | 570 / 31 | 0.1444 - 499.7 | 0.839 |
| MIRA | 100 | 100 | 50 | 50 | 0 | 0 | 0 | 100 | 79 | 162 / 13 | 82.54 - 783.6 | 0.943 |
| ROT | 100 | 100 | 100 | 0 | 0 | 0 | 0 | 100 | 90 | 737 / 33 | 0.4669 - 87.54 | 0.422 |
| **total** | **1200** | **1200** | **402** | **200** | **283** | **282** | **33** | **1200** | **1096** | 374 / 23 | | |

Subtypes (`subtype` column): T2CEP has 43 BLHer, 33 WVir, 19 RVTau and 5 pWVir. ACEP has 66 F, 33 1O and
1 `MUL`. DSCT has 87 single-mode and 13 multi-mode. ECL_C is all `C`, ECL_D all `NC`, ELL all `ELL` and
MIRA all `Mira`. ROT has no subtype.

Epochs and baseline per band (`baseline` = last − first `time`):

| field | band | rows | median n_det | 10th–90th pct n_det | median baseline (d) | median err (mag) |
|---|---|---|---|---|---|---|
| ALL | I | 1200 | 374 | 114 - 929 | 2267 | 0.013 |
| ALL | V | 1096 | 23 | 10 - 77 | 1972 | 0.015 |
| BLG | I | 402 | 517 | 117 - 2191 | 2409 | 0.013 |
| BLG | V | 337 | 29 | 10 - 131 | 2311 | 0.027 |
| GD | I | 200 | 143 | 101 - 187 | 1649 | 0.007 |
| GD | V | 176 | 12 | 10 - 15 | 729 | 0.014 |
| LMC | I | 283 | 408 | 112 - 690 | 2246 | 0.013 |
| LMC | V | 281 | 23 | 10 - 124 | 2062 | 0.011 |
| SMC | I | 282 | 485 | 177 - 706 | 2653 | 0.015 |
| SMC | V | 277 | 38 | 14 - 53 | 1972 | 0.013 |
| GAL | I | 33 | 161 | 109 - 1060 | 2424 | 0.008 |
| GAL | V | 25 | 13 | 10 - 106 | 780 | 0.008 |

The I range is 54–17,538 epochs. BLG high-cadence fields reach > 10k epochs. Baselines reach 5198 d:
the LMC/SMC ECL/ELL release runs to 2024, and BLG ROT runs to early 2024.

## Columns (`ogle_validation.parquet`)

The core columns come first, in the requested order:

| column | type | meaning |
|---|---|---|
| `source_id` | str | OGLE OCVS identifier, e.g. `OGLE-LMC-RRLYR-01234`, `OGLE-BLG-ECL-123456`, `OGLE-GD-LPV-000201`. |
| `set` | str | `periodic` for every row (no nulls, see top). |
| `class_label` | str | RRab, RRc, DCEP_F, DCEP_1O, T2CEP, ACEP, DSCT, ECL_C, ECL_D, ELL, MIRA, ROT. |
| `period` | float | OGLE catalogue period (d). Orbital for ECL_C/ECL_D/ELL, primary for MIRA/ROT. |
| `period_source` | str | e.g. `OGLE-IV OCVS lmc/ecl/ecl.dat 'Orbital period'`. |
| `field` | str | `BLG`, `GD`, `LMC`, `SMC`, `GAL` (from the ID; GAL = OGLE's Milky-Way anomalous Cepheids, bulge and disk). |
| `ra`, `dec` | float | OGLE position (deg, J2000). |
| `band` | str | `I` or `V`. |
| `n_det` | int | Epochs after cleaning. |
| `baseline` | float | Last − first `time` (d). |
| `time` | list<float64> | **BJD_TDB, full JD**, sorted ascending. |
| `mag`, `mag_err` | list<float64> | OGLE DIA magnitude (I or V) and its published uncertainty. |
| `hjd` | list<float64> | OGLE's published HJD (UTC-based), normalised to full JD. |

Further columns:

| group | columns |
|---|---|
| labels | `period_kind` (pulsation / orbital / primary), `subtype` (OGLE subtype or mode), `ogle_table`, `sel_tier` (`with_v` / `open`), `bands` (`I` or `I,V`), `series` (always `OGLE-IV`) |
| catalogue (varchive `ogle_periods`) | `period_err`, `period_2`, `period_3` (secondary/tertiary periods where published), `t0_bjd_tdb`, `t0_kind` (max / min = primary eclipse / null), `cat_amp_i` (OGLE I amplitude; for ecl/ell tables, which have no amplitude column, this is presumably the primary-eclipse depth), `cat_mag_i`, `cat_mag_v` (intensity-mean mags; for ecl/ell, mags at maximum light) |
| position | `l`, `b` (galactic, deg), `sky_cell` (selection cell) |
| per-band diagnostics | `cat_mag` (the band's catalogue mag), `median_mag`, `mag_offset` = median − cat, `mag_std_robust` (1.4826·MAD), `mag_err_median`, `chi2_red_const` (reduced χ² about the weighted mean), `n_cycles` = baseline / period, `fourier_r2_I` (per source, see Period conventions), `bjd_minus_hjd_s` (median `time − hjd`, s) |
| cleaning | `n_det_raw`, `n_drop_bad`, `n_drop_time`, `n_drop_dup`, `n_same_time` |
| provenance | `n_det_ogle3_band`, `n_det_ogle2_band` (OGLE-III/II points available but not used), `varchive_chunk` (curve/sources chunk file name), `ogle_tarball` (OGLE tarball the unit came from) |

## Reproducing

Run from the repository root with its venv. Every script takes its paths as arguments.
`-I` keeps the interpreter isolated from the data directories. Only `ogle_02` touches the NAS, and it
only reads.

```bash
PY=.venv/Scripts/python.exe
VA=../varchive/staging/ogle                                      # read-only
$PY -I data_scripts/ogle_01_select_targets.py $VA data/ogle            # ~30 s
$PY -u -I data_scripts/ogle_02_extract_curves.py data/ogle/targets.csv \
    "//laughtale56/Local Backups/varchive/staging_archive/ogle/curves" \
    data/ogle/cache data/ogle/extract_manifest.jsonl                   # ~3 min, resumable (skips cached chunks)
$PY -I data_scripts/ogle_03_build_dataset.py data/ogle/targets.csv data/ogle/cache data/ogle \
    data/ogle/selection_stats.json > data/ogle/build.log               # ~5 s
```

The extraction was run detached with PowerShell `Start-Process`, logging to `extract.log`.

## Caveats

* **OGLE-IV only.** Merging OGLE-III (2001–2009) would roughly double the baseline for those BLG stars,
  but needs per-phase zero points. `n_det_ogle3_band` shows what exists: 78 BLG I rows, median 120 points.
  OGLE's periods may come from longer (OGLE-II/III/IV) data than the curves given here.
* **V is sparse.** The median is 23 points. In GD it is 10–15 points over a median of 729 d.
  104 sources have I only.
* **Few cycles for long periods.** 7 MIRA I rows and 20 MIRA V rows (and 1 ELL V row) cover fewer than
  2 cycles (`n_cycles`). The longest Mira (783.6 d, GD) has a 507-day OGLE-IV curve.
* **Hard but correct labels.**
  * Faint Magellanic δ Scuti stars sit at I ≈ 20–21 with errors of 0.15–0.3 mag. 24 DSCT have
    `fourier_r2_I` < 0.3.
  * ROT spots evolve over the 14-year baseline, so a fixed-period fit explains little (median R² 0.42,
    29 below 0.3).
  * Narrow detached eclipses are poorly captured by 6 harmonics (ECL_D median 0.71).
  * OGLE's C/NC morphology gives some long-period "contact" systems (up to 11.1 d).
  * Red-giant ellipsoidals reach orbital periods of 500 d.
* **Selection bias.** 70% of each class is drawn from stars with ≥ 10 V epochs, which favours brighter,
  less reddened stars, especially in BLG and GD. Classes are balanced (100 each) and fields are balanced
  within a class, so neither class nor field priors are the sky's. The label-conflict cut is
  conservative (for example, BLG RR Lyrae also listed in the M54 catalogue were removed).
* **Magnitudes.** `mag_offset` exceeds 0.5 mag only for Miras (29 I / 37 V rows), from their
  multi-magnitude amplitudes and intensity-mean catalogue mags. ECL/ELL catalogue mags are at maximum light, so their
  offsets are positive by construction.
* **Errors.** OGLE's published uncertainties are known to be underestimated for bright stars (see OGLE's
  `ogle4/errorbars/` correction, Skowron et al. 2016). No correction was applied, and `chi2_red_const` is
  only a variability measure here.
* **varchive dependency.** Labels, curves and the BJD_TDB conversion are varchive's (read-only staging,
  2026-08-25 / 2026-09-15). The `time − hjd` check above confirms that the conversion is consistent.
  Fourier coefficients and eclipse depths from the OCVS tables are not carried, because varchive's
  `ogle_periods` does not keep them.
