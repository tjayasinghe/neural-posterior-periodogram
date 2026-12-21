# ASAS-SN validation set

`light_curves.parquet`: 126 ASAS-SN g-band light curves of VSX variables (Cepheids, δ Scuti,
eclipsing binaries, long-period, rotational and RR Lyrae stars), with VSX periods and types.

- **Source:** a copy of `benchmarks/dataset/light_curves.parquet` from
  [cuPeriod](https://github.com/tjayasinghe/cuPeriod), its real-data benchmark set, where the file
  is committed. It joins a 72-star curated core, whose VSX periods ASAS-SN photometry confirms
  within 1%, to a 54-star extension of harder classes (`benchmarks/dataset/download_extension.py`).
  cuPeriod's `benchmarks/README.md` describes it.
- **Columns used by `npp.data.load_asassn`:** `asas_sn_id`, `jd`, `mag`, `mag_err`,
  `vsx_period`, `vsx_type`, `broad_class`, `n_det`, `baseline`.
- **In git:** no (`*.parquet` is ignored). Copy it from a cuPeriod checkout to rebuild the set.
