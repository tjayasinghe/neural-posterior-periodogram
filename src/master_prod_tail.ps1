# The GPU-only remainder of master_prod.ps1: the three shuffled-null sets the production model
# had not reached when the GPU was taken by other work. The split-half sigma tests were run on
# CPU instead (sigma_split_test.py --cpu), so they are not repeated here. Waits for the GPU like
# master_prod.ps1, then rebuilds the tables and figures.
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$log = "runs\master_prod.log"
$mine = 'src[\\/](train|eval_sim|eval_real|sigma_split_test|fap_baseline|baselines|make_figures|plot_examples|speed|refine_check|analysis|round2_summary|prod_summary)\.py'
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
function Run($a, $out = "results\prod_py.log", $gpu = $true) {
    if ($gpu) { Wait-GpuFree }
    Say ("run " + ($a -join " "))
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $wd -NoNewWindow -PassThru `
        -RedirectStandardOutput "$out.tmp.out" -RedirectStandardError "$out.tmp.err" -Wait
    Get-Content "$out.tmp.out", "$out.tmp.err" | Out-File $out -Append -Encoding utf8
}
function Table($a, $dest) {
    Say ("table " + ($a -join " ") + " > $dest")
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $wd -NoNewWindow -PassThru `
        -RedirectStandardOutput $dest -RedirectStandardError "results\prod_py.log.tmp.err" -Wait
}

Say "tail: start"
$ck = "runs/prod_v3/ckpt.pt"
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"
$env:PYTHONIOENCODING = "utf-8"
foreach ($ds in @("s82_shuf", "ogle_shuf", "gaia_shuf")) {
    if (-not (Test-Path "results\npp_prod_$ds.parquet")) {
        Run @("-u", "src/eval_real.py", $ck, $ds, "--tag", "prod")
    }
}
Table @("src/analysis.py", "prod", "v2", "ens") "results\tables.md"
Table @("src/prod_summary.py") "results\tables_prod.md"
Run @("src/make_figures.py", "--tag", "prod", "--sim-tag", "prod_simv3") "results\prod_py.log" $false
Say "PROD_DONE"
