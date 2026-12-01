# Run the pinned D2/D3 online-only confirmation on two local NVIDIA GPUs.
# No source checkpoint writes, no model release, no implicit CUDA torch install.
[CmdletBinding()]
param(
    [ValidateSet("d2", "d3")][string]$Protocol = "d2",
    [string]$Python = "python",
    [string]$ScreenZip = "frozen-v2.zip",
    [int]$DonorGPU = 0,
    [int]$RecipientGPU = 1,
    [switch]$InstallDependencies
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if ($DonorGPU -eq $RecipientGPU -or $DonorGPU -lt 0 -or $RecipientGPU -lt 0) {
    throw "The experiment requires two distinct visible CUDA device indices."
}
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "60"
$env:IMPRINT_PROTOCOL = $Protocol
$env:IMPRINT_DONOR_GPU = "$DonorGPU"
$env:IMPRINT_RECIPIENT_GPU = "$RecipientGPU"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$run = Join-Path "lab/runs" "imprint-$Protocol-local-$stamp"
$log = "$run.log"
$bundle = "$run-evidence.zip"
New-Item -ItemType Directory -Force "lab/runs" | Out-Null
if (Test-Path $run) { throw "Run already exists: $run" }
$expected = "e07d9f5c152040dbe9f555b8b706436cb36625d6ea457f368eac7b7ffb8039fe"
if (-not (Test-Path $ScreenZip)) {
    if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
        throw "Place the pinned screening ZIP at $ScreenZip (see the D2 guide) or install/authenticate gh."
    }
    # cmd redirection is byte-safe in Windows PowerShell 5.1 as well as PS7.
    $download = "$ScreenZip.download"
    $cmd = 'gh api repos/FiveTechSoft/weights/actions/artifacts/15459720965/zip > "' + $download + '"'
    & cmd.exe /d /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "Artifact download failed. Download the pinned ZIP manually." }
    if ((Get-FileHash $download -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
        throw "Downloaded artifact SHA256 mismatch."
    }
    Move-Item $download $ScreenZip
}
if ((Get-FileHash $ScreenZip -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) {
    throw "Screen ZIP SHA256 mismatch; do not substitute a different file."
}
$ScreenZip = (Resolve-Path $ScreenZip).Path
& $Python -c "import torch; assert torch.cuda.is_available(), 'CUDA torch required'; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
if ($LASTEXITCODE -ne 0) { throw "Install a CUDA-enabled PyTorch build compatible with your NVIDIA driver in this Python environment first." }
if ($InstallDependencies) {
    & $Python -m pip install "transformers==5.24.1" "huggingface_hub==2.4.0" "safetensors==0.8.0" "numpy==2.4.6" "gguf>=0.10.0"
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
}
$preflight = @'
import json, os, sys, torch, transformers, huggingface_hub, safetensors, numpy
from lab.probes.pretrained_edits import imprint_causal_diagnostics as d
assert sys.version_info >= (3, 11), "Python 3.11+ required"
expected = {"transformers": (transformers.__version__, "5.24.1"),
            "huggingface_hub": (huggingface_hub.__version__, "2.4.0"),
            "safetensors": (safetensors.__version__, "0.8.0"),
            "numpy": (numpy.__version__, "2.4.6")}
for name, (actual, wanted) in expected.items():
    assert actual == wanted, f"{name}: {actual} != {wanted}; use -InstallDependencies in a dedicated environment"
assert torch.cuda.device_count() >= 2, "Two CUDA devices required"
devices = []
for key, minimum in (("IMPRINT_DONOR_GPU", 8), ("IMPRINT_RECIPIENT_GPU", 4)):
    i = int(os.environ[key])
    assert i < torch.cuda.device_count(), f"CUDA index {i} is not visible"
    free, total = torch.cuda.mem_get_info(i)
    devices.append(dict(index=i, name=torch.cuda.get_device_name(i), free_gib=free/2**30, total_gib=total/2**30))
    assert free >= minimum*2**30, f"GPU {i} needs at least {minimum} GiB free for preflight; actual peak may be higher"
print(json.dumps(dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                      devices=devices, case_sha=d.imprint_d3.CASE_SHA if os.environ['IMPRINT_PROTOCOL']=='d3' else d.D2_CASE_SHA), indent=2))
'@
& $Python -c $preflight
if ($LASTEXITCODE -ne 0) { throw "Preflight failed. Send the error; do not change experiment precision or cases." }
Write-Host "$Protocol`: donor cuda:$DonorGPU, recipient cuda:$RecipientGPU, FP32, fixed cohort."
Write-Host "Output: $run"
$exitCode = 1
try {
    $ErrorActionPreference = "Continue"
    & $Python -u -m lab.probes.pretrained_edits.imprint_causal_diagnostics --protocol $Protocol --compact-batches --dtype float32 --frozen-screen $ScreenZip --donor-device "cuda:$DonorGPU" --recipient-device "cuda:$RecipientGPU" --out $run 2>&1 | Tee-Object -FilePath $log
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
if ($exitCode -ne 0) { throw "$Protocol exited with code $exitCode. Send the evidence ZIP or terminal error." }
Write-Host "$Protocol finished. Read the verdict in $run/report.json; completion alone is not a pass."
