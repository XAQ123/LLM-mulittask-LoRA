# Ortho-LoRA Reproduction Status

**Date**: 2026-06-23  
**Environment**: `conda` env `llama`, Python 3.10, PyTorch 2.10.0+cu130  
**GPU**: NVIDIA GeForce RTX 5070, 12GB VRAM  
**VS Code**: opened at `F:\skills安装\sample-wise-lora-mtl`

## Implemented

- `experiments/m1/train_glue_lora.py`
  - Shared RoBERTa encoder with LoRA on query/value projections.
  - Per-task classifier heads for MNLI, QQP, and SST-2.
  - Methods: `single`, `joint`, `ortho_lora`, `pcgrad`, `sampleguard`.
- `experiments/m1/run_ortho_lora_suite.py`
  - Smoke suite.
  - Full Ortho-LoRA reproduction suite.
  - JSON summaries and per-run stdout/stderr logs.
- `scripts/run_ortho_lora_suite.ps1`
  - Direct launcher using the `llama` env Python executable.

## Completed Checks

### Smoke

Path: `results/m1/smoke_20260623_003349/suite_summary.json`

All smoke runs completed:

| Run | Status | Avg Primary | Worst Primary | Note |
|---|---|---:|---:|---|
| SMOKE_JOINT_R4 | DONE | 0.3879 | 0.2500 | tiny random model, 2 train steps |
| SMOKE_ORTHO_R4 | DONE | 0.3879 | 0.2500 | gradient projection path exercised |
| SMOKE_SAMPLEGUARD_R4 | DONE | 0.3879 | 0.2500 | projection ratio 0.625 over 48 group-samples |

### RoBERTa Micro Checks

- Ortho-LoRA 1-step RoBERTa-base check: `results/m1/roberta_micro_ortho/metrics.json`
- SampleGuard 1-step RoBERTa-base check: `results/m1/roberta_micro_sampleguard/metrics.json`

Both ran on CUDA and wrote metrics.

### RoBERTa Pilot

Path: `results/m1/pilot_roberta/full_ortho_lora_20260623_005015/suite_summary.json`

This is not a paper-result run. It used 20 train steps and 128 eval examples per task.

| Run | Status | Avg Primary | Worst Primary | Note |
|---|---|---:|---:|---|
| ORIG_JOINT_R8 | DONE | 0.2969 | 0.0000 | QQP F1 collapsed under very short training |
| ORIG_ORTHO_R8 | DONE | 0.2969 | 0.0000 | tied with Joint in pilot |
| OURS_SAMPLEGUARD_R8 | DONE | 0.2969 | 0.0000 | projection ratio 0.7229 over 480 group-samples |

Conclusion: pilot validates code and overhead, but is too short to support a quality claim.

## Full Background Run

Launched:

- Root: `results/m1/full_background_20260623_005256`
- Suite: `results/m1/full_background_20260623_005256/full_ortho_lora_20260623_005256`
- Launch info: `results/m1/full_background_20260623_005256/launch_info.json`
- Runner stdout: `results/m1/full_background_20260623_005256/launcher_stdout.log`
- Runner stderr: `results/m1/full_background_20260623_005256/launcher_stderr.log`
- Process id at launch: `41596`
- Active child train process observed: `39976`

Command:

```powershell
C:\Users\22156\Miniconda3\envs\llama\python.exe experiments\m1\run_ortho_lora_suite.py --suite full_ortho_lora --model-name roberta-base --epochs 10 --batch-size 32 --eval-batch-size 64 --seed 0 --ranks 4 8 16 32 --sampleguard-samples-per-task 32 --output-root F:\skills安装\sample-wise-lora-mtl\results\m1\full_background_20260623_005256 --stop-on-failure
```

Initial health check:

- First run: `ORIG_SINGLE_MNLI_R8`
- Observed progress: 264 / 122720 training steps after launch.
- GPU memory: about 4.7GB used.
- GPU utilization: about 90%.
- Estimated first-run ETA from tqdm: about 3 hours.

## Monitoring Commands

```powershell
Get-Process -Id 41596,39976 -ErrorAction SilentlyContinue
nvidia-smi
Get-Content results\m1\full_background_20260623_005256\launcher_stdout.log -Tail 20
Get-Content results\m1\full_background_20260623_005256\full_ortho_lora_20260623_005256\ORIG_SINGLE_MNLI_R8\stderr.log -Tail 20
Get-Content results\m1\full_background_20260623_005256\full_ortho_lora_20260623_005256\suite_summary.json -ErrorAction SilentlyContinue
```

## Caveats

- The paper does not provide official code, seeds, warmup, classifier-head policy, or task cycling policy. This is a from-paper reproduction.
- The full run is still in progress; no full quality claim is supported yet.
- Exact SampleGuard with 32 samples per task per step is expensive because it performs per-sample LoRA backward passes.

## Monitor Snapshot: 2026-06-23 08:48

Completed full-suite runs:

| Run | Avg Primary | Worst Primary | MNLI | QQP | SST-2 |
|---|---:|---:|---:|---:|---:|
| ORIG_SINGLE_MNLI_R8 | 0.8737 | 0.8737 | 0.8737 | - | - |
| ORIG_SINGLE_QQP_R8 | 0.8719 | 0.8719 | - | 0.8719 | - |
| ORIG_SINGLE_SST2_R8 | 0.9335 | 0.9335 | - | - | 0.9335 |
| ORIG_JOINT_R4 | 0.8762 | 0.8344 | 0.8539 | 0.8344 | 0.9404 |
| ORIG_ORTHO_R4 | 0.8761 | 0.8353 | 0.8504 | 0.8353 | 0.9427 |
| ORIG_JOINT_R8 | 0.8774 | 0.8394 | 0.8559 | 0.8394 | 0.9369 |

Current active run:

- `ORIG_ORTHO_R8`
- Process id: `25408`
- Observed progress: about 29 / 21050 steps at 08:48.
- GPU memory: about 5.2GB used.
- GPU utilization: about 95%.

Implementation sanity note:

- `ORIG_ORTHO_R4` logged cumulative `task_conflicts = 896` over 212 history rows, so the Ortho projection path was exercised.
- Rank-4 Ortho did not improve average score over Joint in this reproduction snapshot (`0.8761` vs `0.8762`), though worst-task improved slightly (`0.8353` vs `0.8344`).
- No method superiority claim is supported yet; rank-8 Ortho and later SampleGuard are still pending.

## Monitor Snapshot: 2026-06-23 09:52

New completed run:

| Run | Avg Primary | Worst Primary | MNLI | QQP | SST-2 |
|---|---:|---:|---:|---:|---:|
| ORIG_ORTHO_R8 | 0.8815 | 0.8400 | 0.8573 | 0.8400 | 0.9472 |

Rank-8 comparison:

| Rank | Method | Avg Primary | Worst Primary | Delta Avg vs Joint | Delta Worst vs Joint |
|---:|---|---:|---:|---:|---:|
| 8 | Joint-LoRA | 0.8774 | 0.8394 | - | - |
| 8 | Ortho-LoRA | 0.8815 | 0.8400 | +0.0041 | +0.0006 |

Interpretation:

- Rank-8 Ortho-LoRA improves over Joint-LoRA in this reproduction, mainly through SST-2 (`0.9472` vs `0.9369`).
- The reproduced absolute average (`0.8815`) remains below the paper's reported Ortho-LoRA average (`0.896`), so this should be treated as a partial from-paper reproduction rather than a perfect numeric match.
- The full rank sweep and SampleGuard comparison are still pending.

Current active run:

- `ORIG_JOINT_R16`
- Process id: `43136`
- GPU memory: about 5.5GB used.
- GPU utilization: about 98%.

## Final Snapshot: 2026-06-24

The full single-seed suite completed. No active training process remains.

Final completed runs:

| Run | Avg Primary | Worst Primary | MNLI | QQP | SST-2 |
|---|---:|---:|---:|---:|---:|
| ORIG_SINGLE_MNLI_R8 | 0.8737 | 0.8737 | 0.8737 | - | - |
| ORIG_SINGLE_QQP_R8 | 0.8719 | 0.8719 | - | 0.8719 | - |
| ORIG_SINGLE_SST2_R8 | 0.9335 | 0.9335 | - | - | 0.9335 |
| ORIG_JOINT_R4 | 0.8762 | 0.8344 | 0.8539 | 0.8344 | 0.9404 |
| ORIG_ORTHO_R4 | 0.8761 | 0.8353 | 0.8504 | 0.8353 | 0.9427 |
| ORIG_JOINT_R8 | 0.8774 | 0.8394 | 0.8559 | 0.8394 | 0.9369 |
| ORIG_ORTHO_R8 | 0.8815 | 0.8400 | 0.8573 | 0.8400 | 0.9472 |
| ORIG_JOINT_R16 | 0.8820 | 0.8396 | 0.8579 | 0.8396 | 0.9484 |
| ORIG_ORTHO_R16 | 0.8779 | 0.8384 | 0.8539 | 0.8384 | 0.9415 |
| ORIG_JOINT_R32 | 0.8813 | 0.8425 | 0.8563 | 0.8425 | 0.9450 |
| ORIG_ORTHO_R32 | 0.8812 | 0.8441 | 0.8567 | 0.8441 | 0.9427 |
| OURS_SAMPLEGUARD_R8 | 0.8816 | 0.8468 | 0.8600 | 0.8468 | 0.9381 |

Main comparison:

- SampleGuard r8 vs Ortho r8: Avg `+0.0001`, Worst `+0.0068`, QQP `+0.0068`, SST-2 `-0.0092`.
- SampleGuard r8 vs Joint r8: Avg `+0.0042`, Worst `+0.0074`.
- SampleGuard projected `75.34%` of considered group-sample gradient units and considered `4,041,324` group-samples.

Interpretation:

- The suite supports a cautious robustness claim for SampleGuard on this single seed: it improves the worst task and QQP compared with Ortho r8.
- It does not yet support a strong average-score claim because the average gain over Ortho r8 is only `+0.0001`.
- More seeds and ablations are needed before writing the result as a paper claim.
