# Round 2: train a 4-member ensemble (simulator v2, no pair bias, independent seeds), two
# members at a time, each pair started only when no foreign python holds a CUDA context.
# Resumable: a member whose stdout already says TRAIN_DONE is skipped.
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$log = "runs\master_ens.log"
$mine = 'src[\\/](train|eval_sim|eval_real|sigma_split_test|fap_baseline|baselines|make_figures|plot_examples|speed|refine_check)\.py'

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
        } else {
            $quiet += 1
            Start-Sleep -Seconds 20
        }
    }
    if ($announced) { Say "GPU free" }
}

function Done($file) { (Test-Path $file) -and (Select-String -Path $file -Pattern "TRAIN_DONE" -Quiet) }

$env:NPP_SIM_VERSION = "2"
foreach ($pair in @(@(101, 102), @(103, 104))) {
    $procs = @()
    $todo = $pair | Where-Object { -not (Done "runs\ens_$_\stdout.log") }
    if (-not $todo) { continue }
    Wait-GpuFree
    foreach ($s in $todo) {
        $run = "runs\ens_$s"
        New-Item -ItemType Directory -Force $run | Out-Null
        Say "train $run (seed $s)"
        $procs += Start-Process -FilePath $py -ArgumentList @("-u", "src/train.py", "--run", "runs/ens_$s",
            "--steps", "16000", "--eval-every", "4000", "--seed", "$s") -WorkingDirectory $wd `
            -RedirectStandardOutput "$run\stdout.log" -RedirectStandardError "$run\stderr.log" `
            -WindowStyle Hidden -PassThru
    }
    $procs | Wait-Process
    Say "pair done: $($todo -join ',')"
}
Say "ENSEMBLE_DONE"
