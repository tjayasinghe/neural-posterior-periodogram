# Round-2 evaluation, started after the ensemble finishes. GPU stage 4 everywhere.
#   ens  = 4-member ensemble (simulator v2, no pair bias)      : full evaluation
#   v2   = round-1 final model                                   : the new sets (OGLE, Gaia)
#   ens_1xx members alone                                       : light (accuracy, P(periodic))
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"
$log = "results\round2.log"
function Say($m) { "$(Get-Date -Format s) $m" | Out-File $log -Append -Encoding utf8 }
$mine = 'src[\\/](train|eval_sim|eval_real|sigma_split_test|fap_baseline|baselines|make_figures|plot_examples|speed|refine_check)\.py'
function Wait-GpuFree {
    # the card is shared with the owner's other projects: never start a step on top of them
    $quiet = 0
    while ($quiet -lt 2) {
        $foreign = @()
        foreach ($l in (& nvidia-smi --query-compute-apps=pid --format=csv,noheader)) {
            $id = 0
            if (-not [int]::TryParse($l.Trim(), [ref]$id)) { continue }
            $p = Get-CimInstance Win32_Process -Filter "ProcessId = $id"
            if ($p -and $p.Name -eq "python.exe" -and $p.CommandLine -notmatch $mine) { $foreign += $id }
        }
        if ($foreign.Count -gt 0) { Say "waiting: foreign GPU job(s) $($foreign -join ',')"; $quiet = 0; Start-Sleep -Seconds 120 }
        else { $quiet += 1; Start-Sleep -Seconds 20 }
    }
}
function Run($a) { Wait-GpuFree; Say ("run " + ($a -join " ")); & $py @a *>> "results\round2_py.log" }

while (-not ((Test-Path "runs\master_ens2.log") -and (Select-String -Path "runs\master_ens2.log" -Pattern "ENSEMBLE_DONE" -Quiet))) {
    Start-Sleep -Seconds 60
}
$ens = "runs/ens_201/ckpt.pt,runs/ens_202/ckpt.pt,runs/ens_203/ckpt.pt,runs/ens_204/ckpt.pt"
$scr = "runs/ens_101/ckpt.pt,runs/ens_102/ckpt.pt"
$sets = @("ztf", "asassn", "s82", "s82_ugr", "s82_r", "ogle", "asassn_shuf", "s82_shuf", "ogle_shuf")
if (Test-Path "data\gaia\gaia_validation.parquet") { $sets += @("gaia", "gaia_shuf") }

# 1. ensemble: simulations (identical v2-simulator test set for ens and v2)
$env:NPP_SIM_VERSION = "2"
Run @("-u", "src/eval_sim.py", $ens, "--tag", "ens_simv2", "--batches", "64")
Run @("-u", "src/eval_sim.py", "runs/v2ft/ckpt.pt", "--tag", "v2_simv2b", "--batches", "64")
Remove-Item Env:\NPP_SIM_VERSION
# 2. ensemble: real data + split-half sigma tests
foreach ($ds in $sets) { Run @("-u", "src/eval_real.py", $ens, $ds, "--tag", "ens") }
foreach ($ds in @("s82", "asassn", "ztf", "ogle", "gaia")) {
    if (Test-Path "results\npp_ens_$ds.parquet") {
        Run @("-u", "src/sigma_split_test.py", "results/npp_ens_$ds.parquet", $ds)
    }
}
# 3. v2 on the new sets
foreach ($ds in @("ogle", "ogle_shuf", "gaia", "gaia_shuf")) {
    if ($sets -contains $ds) { Run @("-u", "src/eval_real.py", "runs/v2ft/ckpt.pt", $ds, "--tag", "v2") }
}
foreach ($ds in @("ogle", "gaia")) {
    if (Test-Path "results\npp_v2_$ds.parquet") {
        Run @("-u", "src/sigma_split_test.py", "results/npp_v2_$ds.parquet", $ds)
    }
}
# 4. members alone (light)
$env:NPP_SIM_VERSION = "2"
foreach ($s in 201, 202, 203, 204, 101, 102) {
    Run @("-u", "src/eval_sim.py", "runs/ens_$s/ckpt.pt", "--tag", "m${s}_simv2", "--batches", "64", "--no-refine")
}
Run @("-u", "src/eval_sim.py", $scr, "--tag", "scr_simv2", "--batches", "64", "--no-refine")
Remove-Item Env:\NPP_SIM_VERSION
foreach ($ds in @("ztf", "asassn", "s82", "ogle", "gaia")) {
    if ($sets -contains $ds) { Run @("-u", "src/eval_real.py", $scr, $ds, "--tag", "scr", "--no-refine", "--n-boot", "0") }
}
foreach ($s in 201, 202, 203, 204) {
    foreach ($ds in @("ztf", "asassn", "s82", "ogle", "gaia")) {
        if ($sets -contains $ds) {
            Run @("-u", "src/eval_real.py", "runs/ens_$s/ckpt.pt", $ds, "--tag", "m$s", "--no-refine", "--n-boot", "0")
        }
    }
}
Say "ROUND2_EVAL_DONE"
