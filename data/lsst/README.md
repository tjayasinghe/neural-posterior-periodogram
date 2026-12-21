# Rubin/LSST validation set

`lsst_validation.parquet`: 140 known variables with LSSTCam photometry from the public alert
stream (January–August 2026), one row per star and band (ugrizy), long format. The loader keeps
the three best-sampled bands.

- **Why not DP1:** DP1 is restricted to data-rights holders; this set uses what the brokers serve
  publicly.
- **Objects:** every ALeRCE LSST object with ≥ 15 detections, whatever its stamp class
  (`alerce_vs.parquet`, 120,892 objects). Each was matched within 1.5″ to varchive's VSX spine and
  kept if the type is clean and the period certain (`targets.csv`).
- **Photometry:** direct-image flux `scienceFlux` (nJy) at each visit, magnitude = 31.4 −
  2.5 log10(flux).
  - Sources: Fink forced photometry (`api.lsst.fink-portal.org/api/v1/fp`) where it exists, which
    is mostly February 2026; ALeRCE detections (`api-lsst.alerce.online`, psfFlux flags clean)
    elsewhere. The latter are 5σ-selected on the difference image.
  - `is_forced` flags each point, and `lsst_forced_validation.parquet` keeps the forced points only
    (129 stars with ≥ 20).
- **Cleaning:** per band, drop points with errors over 10× the median, then points outside the
  1–99% range padded by 30% (+0.05 mag). This removes 0.9% of points, mostly forced photometry
  2–8 mag too faint.
- **Build:**

  ```bash
  python -I data_scripts/lsst_build.py crawl data/lsst
  python -I data_scripts/lsst_build.py match <varchive>/staging data/lsst
  python -I data_scripts/lsst_build.py fetch data/lsst
  ```

  Run these with the `data` extra (`uv sync --extra data`). Raw per-star data are kept in `parts/`; `finalize` redoes the cleaning.
