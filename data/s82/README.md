# SDSS Stripe 82 RR Lyrae set

`s82_rrlyrae.parquet`: 100 Stripe 82 RR Lyrae (80 RRab, 20 RRc) with ugriz light curves and
the periods of Sesar et al. (2010).

- **Source:** a copy of `benchmarks/dataset/s82_rrlyrae.parquet` from
  [cuPeriod](https://github.com/tjayasinghe/cuPeriod). cuPeriod's
  `benchmarks/dataset/download_s82_rrlyrae.py` downloads it from the Sesar et al. (2010) data
  release.
- **Columns used by `npp.data.load_s82`:** `sesar_id`, `band`, `mjd`, `mag`, `mag_err`,
  `p_sesar`, `rrl_type`.
- **In git:** no (`*.parquet` is ignored). Copy it from a cuPeriod checkout to rebuild the set.
