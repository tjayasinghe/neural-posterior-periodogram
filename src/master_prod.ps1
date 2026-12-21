# Production model: no pair bias, simulator v3, from scratch, 52k steps (= v1 + v2 length),
# then the full five-survey validation. Every GPU step waits until no foreign python holds a
# CUDA context. Resumable: finished steps are skipped (TRAIN_DONE / results files present).
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$log = "runs\master_prod.log"
$mine = 'src[\\/](train|eval_sim|eval_real|sigma_split_test|fap_baseline|baselines|make_figures|plot_examples|speed|refine_check|analysis|round2_summary)\.py'
function Say($m) { "$(Get-Date -Format s) $m" | Out-File $log -Append -Encoding utf8 }
function Wait-GpuFree {
    $quiet = 0
    $announced = $false
    while ($quiet -lt 2) {
        $foreign = @()
        foreach ($l in (& nvidia-smi --query-compute-apps=pid --format=csv,noheader)) {
            $id = 0
            if (-not [int]::TryParse($l.Trim(), [ref]$id)) { continue }
            $p = Get-CimInstance Win32_Process -Filter "ProcessId = $id"
            if ($p -and $p.Name -eq "python.exe" -and $p.CommandLine -notmatch $mine) { $foreign += $id }
        }
        if ($foreign.Count -gt 0) {
            if (-not $announced) { Say "waiting: foreign GPU job(s) $($foreign -join ',')"; $announced = $true }
            $quiet = 0
            Start-Sleep -Seconds 120
        } else { $quiet += 1; Start-Sleep -Seconds 20 }
    }
    if ($announced) { Say "GPU free" }
}
function Run($a, $out = "results\prod_py.log") {
    Wait-GpuFree
    Say ("run " + ($a -join " "))
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $wd -NoNewWindow -PassThru `
        -RedirectStandardOutput "$out.tmp.out" -RedirectStandardError "$out.tmp.err" -Wait
    Get-Content "$out.tmp.out", "$out.tmp.err" | Out-File $out -Append -Encoding utf8
}

# 1. train
$run = "runs\prod_v3"
if (-not ((Test-Path "$run\stdout.log") -and (Select-String -Path "$run\stdout.log" -Pattern "TRAIN_DONE" -Quiet))) {
    New-Item -ItemType Directory -Force $run | Out-Null
    Wait-GpuFree
    Say "train $run"
    $env:NPP_SIM_VERSION = "3"
    $p = Start-Process -FilePath $py -ArgumentList @("-u", "src/train.py", "--run", "runs/prod_v3", "--steps", "52000",
        "--eval-every", "4000", "--seed", "31", "--workers", "6") -WorkingDirectory $wd -WindowStyle Hidden `
        -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" -PassThru
    $p | Wait-Process
    Remove-Item Env:\NPP_SIM_VERSION
    Say "trained"
}
$ck = "runs/prod_v3/ckpt.pt"
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"
# 2. simulations: v3 test set (prod, plus v2 and a round-2 member for comparison) and the v2 test set
$env:NPP_SIM_VERSION = "3"
Run @("-u", "src/eval_sim.py", $ck, "--tag", "prod_simv3", "--batches", "64")
Run @("-u", "src/eval_sim.py", "runs/v2ft/ckpt.pt", "--tag", "v2_simv3", "--batches", "64", "--no-refine")
Run @("-u", "src/eval_sim.py", "runs/ens_204/ckpt.pt", "--tag", "m204_simv3", "--batches", "64", "--no-refine")
$env:NPP_SIM_VERSION = "2"
Run @("-u", "src/eval_sim.py", $ck, "--tag", "prod_simv2", "--batches", "64")
Remove-Item Env:\NPP_SIM_VERSION
# 3. real data (full: GPU stage 4 with bootstrap + jackknife), nulls, split-half sigma tests
foreach ($ds in @("ztf", "asassn", "s82", "s82_ugr", "s82_r", "ogle", "gaia",
                  "asassn_shuf", "s82_shuf", "ogle_shuf", "gaia_shuf")) {
    Run @("-u", "src/eval_real.py", $ck, $ds, "--tag", "prod")
}
foreach ($ds in @("s82", "asassn", "ztf", "ogle", "gaia")) {
    Run @("-u", "src/sigma_split_test.py", "results/npp_prod_$ds.parquet", $ds)
}
# 4. figures and tables
Run @("src/make_figures.py", "--tag", "prod", "--sim-tag", "prod_simv3")
Say "PROD_DONE"
