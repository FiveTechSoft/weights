# B5a: selective SwiGLU address diagnostics, no parameter writes.
[CmdletBinding()]
param([string]$Python = "python", [int]$GPU = 0)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$env:C2W_GPU = "$GPU"
& $Python -c "import os,torch; i=int(os.environ['C2W_GPU']); assert torch.cuda.is_available() and 0<=i<torch.cuda.device_count(); free,total=torch.cuda.mem_get_info(i); assert free>=4*2**30; print(torch.__version__,torch.cuda.get_device_name(i),round(free/2**30,2),'GiB free')"
if ($LASTEXITCODE -ne 0) { throw "CUDA preflight failed." }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = Join-Path "lab/runs" "c2w-b5a-local-$stamp"
$log = "$run.log"
$bundle = "$run-evidence.zip"
$exitCode = 1
try {
    $ErrorActionPreference = "Continue"
    & $Python -u -m lab.probes.pretrained_edits.context_to_weights_b5a --device "cuda:$GPU" --out $run 2>&1 | Tee-Object -FilePath $log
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
}
if ($exitCode -ne 0) { throw "C2W B5a failed with exit code $exitCode; send evidence ZIP." }
Write-Host "C2W B5a finished. See $run/report.json."
