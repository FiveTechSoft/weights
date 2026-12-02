# C2W A1/A2 only: context acquisition and cache replay on one GPU.
[CmdletBinding()]
param(
    [string]$Python = "python",
    [int]$GPU = 0
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:C2W_GPU = "$GPU"
& $Python -c "import os,torch,transformers,safetensors; i=int(os.environ['C2W_GPU']); assert torch.cuda.is_available() and 0<=i<torch.cuda.device_count(), 'CUDA device unavailable'; free,total=torch.cuda.mem_get_info(i); assert free>=4*2**30, 'At least 4 GiB free required'; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(i), round(free/2**30,2), 'GiB free')"
if ($LASTEXITCODE -ne 0) { throw "CUDA preflight failed. Use the existing D2-D6 environment and a free GPU." }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = Join-Path "lab/runs" "c2w-a12-local-$stamp"
$log = "$run.log"
$bundle = "$run-evidence.zip"
New-Item -ItemType Directory -Force "lab/runs" | Out-Null
if (Test-Path $run) { throw "Run already exists: $run" }
$exitCode = 1
try {
    $ErrorActionPreference = "Continue"
    & $Python -u -m lab.probes.pretrained_edits.context_to_weights --device "cuda:$GPU" --out $run 2>&1 | Tee-Object -FilePath $log
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = "Stop"
    # Small evidence only. Keep the actual KV/activation tensors locally.
    $items = @()
    if (Test-Path $run) {
        $items += @(Get-ChildItem -LiteralPath $run -File -Filter "*.json" | ForEach-Object { $_.FullName })
    }
    if (Test-Path $log) { $items += (Resolve-Path $log).Path }
    if ($items.Count -gt 0) {
        Compress-Archive -LiteralPath $items -DestinationPath $bundle -Force
        Write-Host "Send this evidence ZIP: $bundle"
    }
    if (Test-Path "$run/captures") { Write-Host "Keep raw tensor captures locally: $run/captures" }
}
if ($exitCode -ne 0) { throw "C2W failed with exit code $exitCode; send the evidence ZIP or terminal error." }
Write-Host "C2W finished. See $run/report.json for the verdict."
