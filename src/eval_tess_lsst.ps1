# TESS and Rubin/LSST validation of the production model: CPU runs first (numba stage 1, no GPU
# needed), classical baselines and the Lomb-Scargle FAP, then the GPU runs once no foreign python
# holds a CUDA context (as in master_prod.ps1), then the CPU-vs-GPU comparison and the tables.
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$log = "runs\eval_tess_lsst.log"
$mine = 'src[\\/](eval_real|baselines|fap_baseline|check_cpu_stage1|analysis)\.py'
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
function Run($a, $gpu) {
    if ($gpu) { Wait-GpuFree }
    Say ("run " + ($a -join " "))
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $wd -NoNewWindow -PassThru `
        -RedirectStandardOutput "results\tess_lsst_py.out.tmp" -RedirectStandardError "results\tess_lsst_py.err.tmp" -Wait
    Get-Content "results\tess_lsst_py.out.tmp", "results\tess_lsst_py.err.tmp" | Out-File "results\tess_lsst_py.log" -Append -Encoding utf8
}

$env:PYTHONIOENCODING = "utf-8"
$ck = "runs/prod_v3/ckpt.pt"
# 1. CPU: the whole pipeline without the GPU, baselines, FAP
$env:CUDA_VISIBLE_DEVICES = "-1"; $env:NUMBA_NUM_THREADS = "16"; $env:OMP_NUM_THREADS = "8"; $env:MKL_NUM_THREADS = "8"
foreach ($ds in @("tess", "lsst", "lsst_forced", "tess_shuf", "lsst_shuf")) {
    Run @("-u", "src/eval_real.py", $ck, $ds, "--tag", "prodcpu", "--device", "cpu") $false
}
foreach ($ds in @("tess", "lsst", "lsst_forced")) {
    Run @("-u", "src/sigma_split_test.py", "results/npp_prodcpu_$ds.parquet", $ds, "--cpu") $false
    Run @("-u", "src/baselines.py", $ds) $false
}
foreach ($ds in @("tess", "lsst", "lsst_forced", "tess_shuf", "lsst_shuf")) { Run @("-u", "src/fap_baseline.py", $ds) $false }
Remove-Item Env:\CUDA_VISIBLE_DEVICES
# 2. GPU
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"
foreach ($ds in @("tess", "lsst", "lsst_forced", "tess_shuf", "lsst_shuf")) {
    Run @("-u", "src/eval_real.py", $ck, $ds, "--tag", "prod") $true
}
# 3. comparison
$env:CUDA_VISIBLE_DEVICES = "-1"
Run @("src/check_cpu_stage1.py", "e2e", "tess", "lsst", "lsst_forced", "tess_shuf", "lsst_shuf") $false
Say "TESS_LSST_DONE"
