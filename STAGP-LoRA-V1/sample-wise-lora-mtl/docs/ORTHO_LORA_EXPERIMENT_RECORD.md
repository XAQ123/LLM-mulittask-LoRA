# Ortho-LoRA Reproduction Experiment Record

**Date**: 2026-06-23  
**Project**: SampleGuard-LoRA  
**Status**: Full single-seed suite completed.  
**Primary source**: arXiv:2601.09684, `literature/2601.09684.pdf`  
**Result root**: `results/m1/full_background_20260623_005256/full_ortho_lora_20260623_005256`

## 1. Experiment Goal

This experiment reproduces the core GLUE setting from Ortho-LoRA and prepares the direct comparison needed for SampleGuard-LoRA.

The immediate goals are:

1. Reproduce Ortho-LoRA's reported comparison against Single-Task LoRA and Joint-LoRA.
2. Check whether the local implementation reproduces the same trend across LoRA ranks.
3. Use the same code path to compare SampleGuard-LoRA, our sample-to-task gradient projection method.
4. Identify reproducibility gaps before treating the numbers as paper-grade evidence.

## 2. Dataset

The experiments use HuggingFace GLUE via `nyu-mll/glue`.

The short dataset name `glue` failed with the current `datasets==5.0.0` / `huggingface_hub` stack, so the implementation uses the namespaced dataset id `nyu-mll/glue`.

| Task | Train Split | Eval Split | Train Size | Eval Size | Input Fields | Primary Metric |
|---|---|---|---:|---:|---|---|
| MNLI | `train` | `validation_matched` | 392,702 | 9,815 | `premise`, `hypothesis` | accuracy |
| QQP | `train` | `validation` | 363,846 | 40,430 | `question1`, `question2` | F1 |
| SST-2 | `train` | `validation` | 67,349 | 872 | `sentence` | accuracy |

For multi-task training, each step samples one batch per task. With batch size 32 per task, the effective step contains up to 96 examples.

## 3. Environment

| Item | Value |
|---|---|
| OS | Windows |
| Conda env | `llama` |
| Python | 3.10 |
| PyTorch | `2.10.0+cu130` |
| GPU | NVIDIA GeForce RTX 5070, 12GB |
| Key packages | `transformers==5.12.1`, `datasets==5.0.0`, `peft==0.19.1`, `accelerate==1.14.0`, `evaluate==0.4.6` |

VS Code was opened at:

```text
F:\skills安装\sample-wise-lora-mtl
```

## 4. Implementation

Main files:

- `experiments/m1/train_glue_lora.py`
- `experiments/m1/run_ortho_lora_suite.py`
- `scripts/run_ortho_lora_suite.ps1`
- `docs/ORTHO_LORA_REPRO_AUDIT.md`

Model setup:

- Backbone: `roberta-base`
- Adapter: LoRA injected into attention `query` and `value` projections
- LoRA alpha: 16
- LoRA dropout: 0.1
- Ranks: 4, 8, 16, 32
- Training epochs: 10
- Learning rate: `5e-4`
- Optimizer: AdamW
- Scheduler: linear decay
- Seed: 0

Task head setup:

- One shared RoBERTa encoder with shared LoRA adapters.
- One classifier head per task because MNLI has 3 labels while QQP and SST-2 have 2 labels.

Implemented methods:

| Method | Description |
|---|---|
| Single-Task LoRA | One task per run, separate adapter training. |
| Joint-LoRA | Shared LoRA trained on the average of task losses. |
| Ortho-LoRA | One backward pass per task; LoRA `A` and `B` gradients are projected separately when task-gradient dot products are negative. |
| PCGrad | Optional global LoRA-gradient PCGrad baseline, implemented but not launched in this full Ortho paper suite. |
| SampleGuard-LoRA | Sample-level guarded projection using per-sample LoRA gradients and EMA task reference gradients. Full run is queued after Ortho paper baselines. |

## 5. Experiment Flow

The run was launched in the background:

```powershell
C:\Users\22156\Miniconda3\envs\llama\python.exe experiments\m1\run_ortho_lora_suite.py --suite full_ortho_lora --model-name roberta-base --epochs 10 --batch-size 32 --eval-batch-size 64 --seed 0 --ranks 4 8 16 32 --sampleguard-samples-per-task 32 --output-root F:\skills安装\sample-wise-lora-mtl\results\m1\full_background_20260623_005256 --stop-on-failure
```

Planned sequence:

1. Single-task references: MNLI, QQP, SST-2 at rank 8.
2. Joint-LoRA and Ortho-LoRA rank sweep: ranks 4, 8, 16, 32.
3. SampleGuard-LoRA rank 8 with `sampleguard_samples_per_task=32`.

Completed sanity checks before the full suite:

| Check | Result Path | Status |
|---|---|---|
| tiny random RoBERTa smoke | `results/m1/smoke_20260623_003349/suite_summary.json` | passed |
| RoBERTa-base Ortho micro | `results/m1/roberta_micro_ortho/metrics.json` | passed |
| RoBERTa-base SampleGuard micro | `results/m1/roberta_micro_sampleguard/metrics.json` | passed |
| RoBERTa-base 20-step pilot | `results/m1/pilot_roberta/full_ortho_lora_20260623_005015/suite_summary.json` | passed |

## 6. Current Results

The table below is based on the completed `suite_summary.json`.

| Run | Method | Rank | Avg Primary | Worst Primary | MNLI | QQP | SST-2 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ORIG_SINGLE_MNLI_R8 | Single | 8 | 0.8737 | 0.8737 | 0.8737 | - | - | DONE |
| ORIG_SINGLE_QQP_R8 | Single | 8 | 0.8719 | 0.8719 | - | 0.8719 | - | DONE |
| ORIG_SINGLE_SST2_R8 | Single | 8 | 0.9335 | 0.9335 | - | - | 0.9335 | DONE |
| ORIG_JOINT_R4 | Joint | 4 | 0.8762 | 0.8344 | 0.8539 | 0.8344 | 0.9404 | DONE |
| ORIG_ORTHO_R4 | Ortho | 4 | 0.8761 | 0.8353 | 0.8504 | 0.8353 | 0.9427 | DONE |
| ORIG_JOINT_R8 | Joint | 8 | 0.8774 | 0.8394 | 0.8559 | 0.8394 | 0.9369 | DONE |
| ORIG_ORTHO_R8 | Ortho | 8 | 0.8815 | 0.8400 | 0.8573 | 0.8400 | 0.9472 | DONE |
| ORIG_JOINT_R16 | Joint | 16 | 0.8820 | 0.8396 | 0.8579 | 0.8396 | 0.9484 | DONE |
| ORIG_ORTHO_R16 | Ortho | 16 | 0.8779 | 0.8384 | 0.8539 | 0.8384 | 0.9415 | DONE |
| ORIG_JOINT_R32 | Joint | 32 | 0.8813 | 0.8425 | 0.8563 | 0.8425 | 0.9450 | DONE |
| ORIG_ORTHO_R32 | Ortho | 32 | 0.8812 | 0.8441 | 0.8567 | 0.8441 | 0.9427 | DONE |
| OURS_SAMPLEGUARD_R8 | SampleGuard | 8 | 0.8816 | 0.8468 | 0.8600 | 0.8468 | 0.9381 | DONE |

Single-task average at rank 8:

```text
(MNLI + QQP + SST-2) / 3 = 0.8930
```

## 7. Comparison Against Ortho-LoRA Paper

Paper table:

| Method | MNLI | QQP | SST-2 | Avg |
|---|---:|---:|---:|---:|
| Single-Task LoRA | 87.4 | 88.1 | 94.2 | 89.9 |
| Joint-LoRA | 85.9 | 86.5 | 92.8 | 88.4 |
| Ortho-LoRA | 87.1 | 87.9 | 93.9 | 89.6 |

Our rank-8 table:

| Method | MNLI | QQP | SST-2 | Avg |
|---|---:|---:|---:|---:|
| Single-Task LoRA | 87.37 | 87.19 | 93.35 | 89.30 |
| Joint-LoRA | 85.59 | 83.94 | 93.69 | 87.74 |
| Ortho-LoRA | 85.73 | 84.00 | 94.72 | 88.15 |

Rank-8 recovery calculation:

| Quantity | Value |
|---|---:|
| Single avg | 0.8930 |
| Joint avg | 0.8774 |
| Ortho avg | 0.8815 |
| Joint-to-single gap | 0.0156 |
| Ortho gain over Joint | 0.0041 |
| Average recovery | 26.3% |

Per-task rank-8 changes:

| Task | Single | Joint | Ortho | Ortho Gain vs Joint | Recovery vs Single Gap |
|---|---:|---:|---:|---:|---:|
| MNLI | 0.8737 | 0.8559 | 0.8573 | +0.0013 | 7.5% |
| QQP | 0.8719 | 0.8394 | 0.8400 | +0.0006 | 2.0% |
| SST-2 | 0.9335 | 0.9369 | 0.9472 | +0.0103 | not a recovery case; Joint already exceeded Single |

## 8. Findings

1. **Rank-8 reproduces a positive Ortho-LoRA trend, but not the paper's magnitude.**  
   Ortho-LoRA improves average score over Joint-LoRA at rank 8 by `+0.0041`, mostly through SST-2. The paper reports a larger average gain of about `+0.012`.

2. **The rank sweep is mixed rather than uniformly positive.**  
   At rank 4, Ortho improves worst-task score slightly but loses average by `0.00009`. At rank 16, Ortho loses both average and worst-task score. At rank 32, Ortho slightly loses average but improves worst-task score. This does not match the paper's monotonic positive rank-ablation table.

3. **The projection code is active, not a no-op.**  
   Ortho-LoRA logs task conflicts. For example, rank 8 recorded `935` task-conflict events over `212` logged rows, with a mean of `4.41` conflicts per logging row.

4. **SampleGuard improves the bottleneck task and worst-task score.**  
   SampleGuard r8 reaches Avg `0.8816` and Worst `0.8468`. Compared with Ortho r8, this is only `+0.0001` average but `+0.0068` worst-task. The improvement comes from QQP (`0.8468` vs `0.8400`) and MNLI (`0.8600` vs `0.8573`), while SST-2 drops (`0.9381` vs `0.9472`).

5. **QQP is the main bottleneck in this reproduction.**  
   The rank-8 Joint QQP F1 is `0.8394`, and Ortho only raises it to `0.8400`. The single-task QQP score is `0.8719`, so most negative transfer remains unresolved.

6. **SST-2 behaves differently from the paper's negative-transfer story.**  
   Joint-LoRA already beats the single-task SST-2 score in this run (`0.9369` vs `0.9335`), and Ortho further improves it to `0.9472`. This makes average recovery look better than worst-task recovery.

7. **SampleGuard is substantially more expensive.**  
   The final SampleGuard run considered `4,041,324` group-sample gradient units, projected `75.34%` of them, and logged `1.014` conflicts per group-sample. It ran much longer than the task-level baselines because it performs per-sample LoRA backward passes.

## 9. Likely Causes Of Reproduction Gap

1. **No official code or exact training policy.**  
   The paper does not specify seeds, warmup, optimizer epsilon, weight decay, checkpoint selection, classifier-head policy, or task cycling details. The current implementation is a faithful from-paper reconstruction, not an official-code replication.

2. **Classifier-head treatment is under-specified.**  
   This implementation keeps one classifier head per task and applies Ortho projection only to LoRA `A/B` parameters. If the original implementation handled heads differently, results can shift.

3. **Task mixing may differ.**  
   This implementation uses balanced one-batch-per-task steps. Because SST-2 is much smaller than MNLI/QQP, it is repeated more often. This may explain strong SST-2 performance and weaker QQP recovery.

4. **Checkpoint selection may differ.**  
   Current numbers use final validation after 10 epochs. The paper may have used best-validation checkpointing or another evaluation timing policy.

5. **Software stack differs.**  
   The reproduction uses `transformers==5.12.1`, `peft==0.19.1`, and `datasets==5.0.0`. Small implementation differences in RoBERTa loading, dropout behavior, schedulers, or LoRA injection can affect GLUE-scale scores.

6. **Single seed only.**  
   All numbers here use seed 0. The observed rank trend could be seed-sensitive.

## 10. Implications For SampleGuard-LoRA

The current single-seed result suggests SampleGuard-LoRA may improve robustness more than average score.

Key comparisons:

| Comparison | Avg Delta | Worst Delta | MNLI Delta | QQP Delta | SST-2 Delta |
|---|---:|---:|---:|---:|---:|
| SampleGuard r8 vs Joint r8 | +0.0042 | +0.0074 | +0.0041 | +0.0074 | +0.0011 |
| SampleGuard r8 vs Ortho r8 | +0.0001 | +0.0068 | +0.0028 | +0.0068 | -0.0092 |
| SampleGuard r8 vs Joint r32 | +0.0004 | +0.0043 | +0.0037 | +0.0043 | -0.0069 |
| SampleGuard r8 vs Ortho r32 | +0.0005 | +0.0028 | +0.0033 | +0.0028 | -0.0046 |

Average recovery from Joint r8 to the single-task average:

| Method | Avg | Gap To Single Avg | Recovery From Joint r8 |
|---|---:|---:|---:|
| Joint r8 | 0.8774 | 0.0156 | - |
| Ortho r8 | 0.8815 | 0.0115 | 26.3% |
| SampleGuard r8 | 0.8816 | 0.0114 | 27.1% |

Interpretation:

- SampleGuard slightly exceeds Ortho r8 in average score.
- The more meaningful gain is worst-task / QQP, where SampleGuard is clearly better in this single-seed run.
- The method does not dominate Ortho on every task because SST-2 drops relative to Ortho.
- This supports a cautious claim: SampleGuard improves worst-task robustness in this controlled setting, but more seeds and ablations are required before a paper-level claim.

## 11. Next Steps

1. Run at least 3 seeds for rank 8 before making a paper claim.
2. Add a best-dev checkpoint option to distinguish final-epoch underperformance from method weakness.
3. Add task mixing ablations:
   - balanced per-task steps,
   - proportional sampling,
   - capped SST-2 repeats.
4. Add a classifier-head policy ablation:
   - project LoRA only,
   - project LoRA plus heads,
   - freeze heads after warmup.
5. If SampleGuard is too slow, test approximate sample-gradient modes before scaling to larger models.
6. Add a speed/overhead table for Joint, Ortho, and SampleGuard.
7. Test whether SampleGuard plus Ortho-style task projection is complementary.

## 12. Monitoring

Useful commands:

```powershell
Get-Process python -ErrorAction SilentlyContinue | Select-Object Id,CPU,StartTime,Path
nvidia-smi
Get-Content results\m1\full_background_20260623_005256\launcher_stdout.log -Tail 80
Get-Content results\m1\full_background_20260623_005256\full_ortho_lora_20260623_005256\suite_summary.json
```

Final status when this document was updated:

```text
Full single-seed suite completed; no active training process remains.
```
