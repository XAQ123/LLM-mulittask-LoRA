# Environment Status

**Date**: 2026-06-17  
**Stage**: M1 preparation  

## Local Hardware

- GPU detected: NVIDIA GeForce RTX 5070
- GPU memory: 12227 MiB
- Driver / CUDA UMD reported by `nvidia-smi`: CUDA 13.3

## Python State

- ARIS bundled Python: Python 3.12.13
- Project venv created: `.venv`
- NumPy available in ARIS bundled Python: yes
- PyTorch in ARIS bundled Python: no
- PyTorch in `.venv`: no

## Attempted Install

Command attempted:

```powershell
& 'F:\skills安装\.aris\bin\python3.cmd' -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Outcome:

- Timed out after 15 minutes.
- `.venv` exists, but `torch` is not installed.

## Current Decision

M0 sanity is complete using NumPy and does not require PyTorch. M1 controlled
GLUE/SuperGLUE experiments require PyTorch/HuggingFace. The next practical step
is to run:

```powershell
.\scripts\setup_m1_env.ps1
```

from a normal PowerShell terminal, or rerun the install with a longer timeout.

## Notes

The local GPU has only 12GB VRAM. It is suitable for M0/M1 small-model work and
possibly very small QLoRA tests, but full LLaMA2-7B experiments will likely need
careful 4-bit settings, short sequence length, gradient checkpointing, or a
larger remote GPU.

