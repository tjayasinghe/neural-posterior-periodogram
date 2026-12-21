#!/usr/bin/env bash
# Full NPP on the CPU (numba stage 1, torch float32 network, numpy stage 4) for random subsets
# of each survey, compared with the stored GPU run of the same checkpoint.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=-1 NUMBA_NUM_THREADS=16 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
for ds in "ztf 200" "asassn 126" "s82 100" "ogle 200" "gaia 300"; do
    set -- $ds
    t0=$(date +%s)
    $PY -u src/eval_real.py runs/prod_v3/ckpt.pt "$1" --tag prodcpu --device cpu --sample "$2" 2>&1 \
        | grep -v "CUDA path" | grep -v "warn" | head -3
    echo "$1: wall $(( $(date +%s) - t0 )) s for $2 light curves"
done
$PY src/check_cpu_stage1.py e2e ztf asassn s82 ogle gaia
echo E2E_DONE
