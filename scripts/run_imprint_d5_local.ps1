# D5 uses only Qwen and one CUDA device. Reuse the environment from D2/D3.
[CmdletBinding()]
param(
    [string]$Python = "python",
    [string]$ScreenZip = "frozen-v2.zip",
    [int]$GPU = 0
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path $ScreenZip)) { throw "The original frozen-v2.zip used for D2/D3 is required." }
$ScreenZip = (Resolve-Path $ScreenZip).Path
if ((Get-FileHash $ScreenZip -Algorithm SHA256).Hash.ToLowerInvariant() -ne "e07d9f5c152040dbe9f555b8b706436cb36625d6ea457f368eac7b7ffb8039fe") {
    throw "Screen ZIP SHA256 mismatch."
}
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:IMPRINT_GPU = "$GPU"
& $Python -c "import os,torch; i=int(os.environ['IMPRINT_GPU']); assert torch.cuda.is_available() and 0<=i<torch.cuda.device_count(), 'CUDA device unavailable'; free,total=torch.cuda.mem_get_info(i); assert free>=4*2**30, 'At least 4 GiB free required'; print(torch.__version__, torch.cuda.get_device_name(i), round(free/2**30,2), 'GiB free')"
if ($LASTEXITCODE -ne 0) { throw "CUDA preflight failed. Use the existing D2/D3 environment and a free GPU." }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = Join-Path "lab/runs" "imprint-d5-local-$stamp"
$log = "$run.log"
$bundle = "$run-evidence.zip"
New-Item -ItemType Directory -Force "lab/runs" | Out-Null
if (Test-Path $run) { throw "Run already exists: $run" }
$exitCode = 1
try {
    $ErrorActionPreference = "Continue"
    & $Python -u -m lab.probes.pretrained_edits.imprint_d5 --frozen-screen $ScreenZip --device "cuda:$GPU" --out $run 2>&1 | Tee-Object -FilePath $log
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = "Stop"
    $items = @()
    if (Test-Path $run) { $items += $run }
    if (Test-Path $log) { $items += $log }
    if ($items.Count -gt 0) {
        Compress-Archive -Path $items -DestinationPath $bundle -Force
        Write-Host "Send this evidence ZIP: $bundle"
    }
}
if ($exitCode -ne 0) { throw "D5 failed with exit code $exitCode; send the evidence ZIP or terminal error." }
Write-Host "D5 finished. See $run/report.json for the verdict."
