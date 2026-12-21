# Full evaluation of one checkpoint.  usage: final_eval.ps1 <ckpt> <tag> [full|light]
param([string]$ckpt, [string]$tag, [string]$mode = "full")
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"
$log = "results\final_$tag.log"
"start $(Get-Date)" | Out-File $log
if ($mode -eq "full") {
    & $py -u src/eval_sim.py $ckpt --tag "${tag}" --batches 64 *>> $log
    $env:NPP_SIM_VERSION = "2"
    & $py -u src/eval_sim.py $ckpt --tag "${tag}_simv2" --batches 32 *>> $log
    Remove-Item Env:\NPP_SIM_VERSION
    foreach ($ds in "s82", "s82_ugr", "s82_r", "asassn", "ztf", "asassn_shuf", "s82_shuf") {
        & $py -u src/eval_real.py $ckpt $ds --tag $tag *>> $log
    }
    foreach ($ds in "s82", "asassn", "ztf") {
        & $py -u src/sigma_split_test.py "results/npp_${tag}_${ds}.parquet" $ds *>> $log
    }
    & $py src/make_figures.py --tag $tag *>> $log
} else {
    & $py -u src/eval_sim.py $ckpt --tag "${tag}" --batches 32 --no-refine *>> $log
    foreach ($ds in "s82", "asassn", "ztf") {
        & $py -u src/eval_real.py $ckpt $ds --tag $tag --no-refine --n-boot 0 *>> $log
    }
}
"FINAL_EVAL_DONE $(Get-Date)" | Out-File $log -Append
