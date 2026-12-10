# C2W B4: audited entity-to-residual bridge, no weight writes.
[CmdletBinding()]
param(
    [string]$A12Run = "lab/runs/c2w-a12-local-20261201-202834",
    [string]$A34Run = "lab/runs/c2w-a34-local-20261201-204222",
    [string]$B2Run = "lab/runs/c2w-b2-local-20261201-210201",
    [string]$B3Run = "lab/runs/c2w-b3-local-20261202-000106",
    [string]$Python = "python",
    [int]$GPU = 0
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path "$A12Run/captures")) { throw "Original A12 captures directory required: $A12Run/captures" }
$A12Run = (Resolve-Path $A12Run).Path
if (-not (Test-Path "$B2Run/report.json")) { throw "Original B2 evidence required: $B2Run" }
$B2Run = (Resolve-Path $B2Run).Path
if (-not (Test-Path "$A34Run/captures")) { throw "Original A34 causal captures required: $A34Run/captures" }
$A34Run = (Resolve-Path $A34Run).Path
if (-not (Test-Path "$B3Run/report.json")) { throw "Original B3 evidence required: $B3Run" }
$B3Run = (Resolve-Path $B3Run).Path
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:C2W_GPU = "$GPU"
& $Python -c "import os,torch; i=int(os.environ['C2W_GPU']); assert torch.cuda.is_available() and 0<=i<torch.cuda.device_count(), 'CUDA device unavailable'; free,total=torch.cuda.mem_get_info(i); assert free>=4*2**30, 'At least 4 GiB free required'; print(torch.__version__, torch.cuda.get_device_name(i), round(free/2**30,2), 'GiB free')"
if ($LASTEXITCODE -ne 0) { throw "CUDA preflight failed." }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = Join-Path "lab/runs" "c2w-b4-local-$stamp"
$log = "$run.log"
$bundle = "$run-evidence.zip"
$exitCode = 1
try {
    $ErrorActionPreference = "Continue"
    & $Python -u -m lab.probes.pretrained_edits.context_to_weights_b4 --a12-run $A12Run --a34-run $A34Run --b2-run $B2Run --b3-run $B3Run --device "cuda:$GPU" --out $run 2>&1 | Tee-Object -FilePath $log
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = "Stop"
    $items = @()
    if (Test-Path $run) { $items += @(Get-ChildItem -LiteralPath $run -File -Filter "*.json" | ForEach-Object { $_.FullName }) }
    if (Test-Path $log) { $items += (Resolve-Path $log).Path }
    if ($items.Count -gt 0) {
        Compress-Archive -LiteralPath $items -DestinationPath $bundle -Force
        Write-Host "Send this evidence ZIP: $bundle"
    }
    if (Test-Path "$run/captures") { Write-Host "Keep candidate factors locally: $run/captures" }
}
if ($exitCode -ne 0) { throw "C2W B4 failed with exit code $exitCode; send evidence ZIP." }
Write-Host "C2W B4 finished. See $run/report.json."
