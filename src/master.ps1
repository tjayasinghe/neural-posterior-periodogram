# Sequential, GPU-polite scheduler for the rest of the study. Before every GPU step it waits
# until no python process outside this study holds a CUDA context (the card is shared with
# the owner's other projects). Every step is skipped if its done-marker already exists, so the
# script can simply be re-launched after an interruption.
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$log = "runs\master.log"
$mine = 'src[\\/](train|eval_sim|eval_real|sigma_split_test|fap_baseline|baselines|make_figures|plot_examples)\.py'

function Say($m) { "$(Get-Date -Format s) $m" | Out-File $log -Append }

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
        } else {
            $quiet += 1
            Start-Sleep -Seconds 20
        }
    }
    if ($announced) { Say "GPU free" }
}

function Done($file, $pattern) { (Test-Path $file) -and (Select-String -Path $file -Pattern $pattern -Quiet) }

function Train($run, $simver, $extra, $outname = "stdout.log") {
    if (Done "$run\$outname" "TRAIN_DONE") { return }
    Wait-GpuFree
    Say "train $run $($extra -join ' ')"
    New-Item -ItemType Directory -Force $run | Out-Null
    $env:NPP_SIM_VERSION = $simver
    $a = @("-u", "src/train.py", "--run", $run) + $extra
    & $py @a > "$run\$outname" 2> "$run\$($outname -replace 'stdout','stderr')"
    Remove-Item Env:\NPP_SIM_VERSION -ErrorAction SilentlyContinue
}

function Evaluate($ckpt, $tag, $mode) {
    if (Done "results\final_$tag.log" "FINAL_EVAL_DONE") { return }
    Wait-GpuFree
    Say "evaluate $tag ($mode)"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$wd\src\final_eval.ps1" $ckpt $tag $mode
}

# 1. finish the main run (resumed from its step-28000 checkpoint after a GPU-memory fix)
if (-not (Done "runs\v1\stdout.log" "TRAIN_DONE")) {
    Train "runs\v1" "1" @("--steps", "40000", "--eval-every", "2000", "--resume", "runs/v1/ckpt.pt") "stdout_resume.log"
}
if (-not (Test-Path "runs\v1\ckpt_final.pt")) { Copy-Item "runs\v1\ckpt.pt" "runs\v1\ckpt_final.pt" }
Evaluate "runs/v1/ckpt_final.pt" "v1" "full"
# 2. v2: fine-tune on simulator v2 (+ common-scale folds, lunar systematics, censoring)
Train "runs\v2ft" "2" @("--steps", "12000", "--eval-every", "3000", "--init", "runs/v1/ckpt_final.pt", "--lr", "1e-4", "--warmup", "300", "--seed", "7")
Evaluate "runs/v2ft/ckpt.pt" "v2" "full"
# 3. ablations on an identical 12k-step schedule (simulator v1)
Train "runs\a0_full" "1" @("--steps", "12000", "--eval-every", "3000")
Evaluate "runs/a0_full/ckpt.pt" "a0" "light"
Train "runs\a1_nopair" "1" @("--steps", "12000", "--eval-every", "3000", "--no-pair-bias")
Evaluate "runs/a1_nopair/ckpt.pt" "a1" "light"
Train "runs\a2_noattn" "1" @("--steps", "12000", "--eval-every", "3000", "--layers", "0")
Evaluate "runs/a2_noattn/ckpt.pt" "a2" "light"
Say "MASTER_DONE"
