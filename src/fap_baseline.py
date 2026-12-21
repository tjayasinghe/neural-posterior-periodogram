"""Classical periodicity-detection baseline: Lomb-Scargle false-alarm probability (Baluev 2008)
on the best-sampled band, same blind frequency range as NPP.

    python src/fap_baseline.py ztf|asassn|s82|asassn_shuf|s82_shuf
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import sys  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.timeseries import LombScargle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_real import SETS  # noqa: E402


def main():
    ds = sys.argv[1]
    lcs, meta = SETS[ds]()
    rows = []
    for lc, (_, m) in zip(lcs, meta.iterrows()):
        b = np.bincount(lc.band).argmax()
        s = lc.band == b
        t, y, dy = lc.t[s], lc.y[s], lc.dy[s]
        T = np.ptp(t)
        ls = LombScargle(t, y, dy)
        f, p = ls.autopower(minimum_frequency=0.5 / T, maximum_frequency=lc.f_max,
                            samples_per_peak=5, method="fast")
        k = int(np.argmax(p))
        fap = float(ls.false_alarm_probability(p[k], minimum_frequency=0.5 / T,
                                               maximum_frequency=lc.f_max, method="baluev"))
        rows.append({"id": m["id"], "fap": fap, "p_ls": 1.0 / f[k], "power": float(p[k])})
    pd.DataFrame(rows).to_parquet(f"results/fap_{ds}.parquet")
    print("FAP_DONE", ds, len(rows))


if __name__ == "__main__":
    main()
