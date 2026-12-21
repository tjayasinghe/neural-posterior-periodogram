# TESS validation set

`tess_validation.parquet`: 458 bright variable stars, one row per star, in the long format of the
OGLE and Gaia sets (`source_id`, `band`="T", list columns `time` (MJD TDB), `mag`, `mag_err`,
`period`, `class_label`, `vsx_type`, `author`, `field` = sectors).

- **Targets:** varchive's VSX spine (read-only), V or G 8.5–12 at maximum, clean VSX types, certain
  periods; 28–40 per class (EW, EA, EB, ELL, RRAB, RRC, HADS, DSCT, DCEP, T2CEP, ROT, and 30 SR
  beyond the sector baseline). `targets.csv` lists the oversampled candidate pool. Seed 20261026.
- **Light curves:** MAST via lightkurve. Products in order of preference: SPOC 2-min PDCSAP,
  TESS-SPOC FFI PDCSAP, QLP SAP. QLP's KSPSAP detrending suppresses periods longer than about a
  day, so its raw SAP flux is used, systematics included.
- **Processing:** up to 3 sectors, default quality mask, normalised per sector, binned to 30 min,
  then magnitudes = −2.5 log10(flux).
- **Build:** `python -I data_scripts/tess_build.py <varchive>/staging data/tess` (needs the `data`
  extra: `uv sync --extra data`). Resumable through `parts/`; `build.log` records each target. `cache/`
  (~0.9 GB of FITS files) can be deleted once the parquet exists.
