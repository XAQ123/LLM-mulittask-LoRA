# M1 Controlled Multi-Task Experiments

M1 starts after M0 sanity has passed.

## Current Status

- M0 NumPy sanity: passed.
- Local GPU: RTX 5070 12GB detected.
- Conda env: `llama` with Python 3.10 and CUDA-enabled PyTorch.
- HuggingFace/PEFT dependencies: installed in `llama`.
- Ortho-LoRA source audit: `docs/ORTHO_LORA_REPRO_AUDIT.md`.

## Environment Setup

The active experiment environment is the user-created conda env:

```powershell
conda run -n llama python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Smoke Test

```powershell
.\scripts\run_ortho_lora_suite.ps1 `
  -Suite smoke `
  -ModelName hf-internal-testing/tiny-random-roberta `
  -Epochs 1 `
  -BatchSize 4 `
  -EvalBatchSize 8
```

## Full Ortho-LoRA Reproduction

```powershell
.\scripts\run_ortho_lora_suite.ps1 `
  -Suite full_ortho_lora `
  -ModelName roberta-base `
  -Epochs 10 `
  -BatchSize 32 `
  -EvalBatchSize 64
```

## Planned M1 Runs

- R004: vanilla multi-task LoRA.
- R005: task-balanced LoRA.
- R006: PCGrad over LoRA task gradients.
- R007: CAGrad if stable.
- R008: Ortho-LoRA reproduction.
- R009: single-task LoRA reference.
- Ours: SampleGuard-LoRA direct comparison at rank 8.

## Implementation Notes

The PyTorch GLUE implementation is:

- `experiments/m1/train_glue_lora.py`
- `experiments/m1/run_ortho_lora_suite.py`
- `scripts/run_ortho_lora_suite.ps1`

The NumPy M0 implementation remains the reference for projection semantics:

- `src/sampleguard_lora/projection.py`
- `src/sampleguard_lora/toy_lora.py`

The PyTorch implementation should preserve the same public concepts:

- per-example adapter gradient vector
- task reference gradient EMA
- sample-to-task conflict score
- guarded projection
- parseable JSON/CSV outputs
