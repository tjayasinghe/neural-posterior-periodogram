# Numba stage 1 vs the CUDA kernels (check_cpu_stage1.py cuda). Needs the GPU for a minute,
# so it waits until no foreign python holds a CUDA context, like master_prod.ps1.
$wd = Split-Path -Parent $PSScriptRoot  # the repository root
$py = Join-Path $wd ".venv\Scripts\python.exe"
Set-Location $wd
$log = "results\cpu_parity_gpu.log"
$mine = 'src[\\/](check_cpu_stage1|eval_real)\.py'
function Say($m) { "$(Get-Date -Format s) $m" | Out-File $log -Append -Encoding utf8 }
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
Say "GPU free; run check_cpu_stage1.py cuda"
$env:PYTHONIOENCODING = "utf-8"; $env:NUMBA_NUM_THREADS = "16"
Start-Process -FilePath $py -ArgumentList @("-u", "src/check_cpu_stage1.py", "cuda") -WorkingDirectory $wd `
    -NoNewWindow -Wait -RedirectStandardOutput "results\cpu_parity_gpu.out" -RedirectStandardError "results\cpu_parity_gpu.err"
Say "PARITY_DONE"
