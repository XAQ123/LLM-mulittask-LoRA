param(
    [string]$VenvPath = ".venv",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu128"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $VenvPath)) {
    & "F:\skills安装\.aris\bin\python3.cmd" -m venv $VenvPath
}

$python = Join-Path $VenvPath "Scripts\python.exe"
& $python -m pip install --upgrade pip

# PyTorch CUDA wheel can be large. If this times out in Codex, run this script
# directly in PowerShell so it can continue without a tool timeout.
& $python -m pip install torch --index-url $TorchIndexUrl --progress-bar on

@'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_version", torch.version.cuda)
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device_name", torch.cuda.get_device_name(0))
'@ | & $python -

& $python -m pip install -r requirements-m1-pypi.txt
