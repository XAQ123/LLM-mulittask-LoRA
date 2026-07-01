# Initial Experiment Results

**Date**: 2026-06-17  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`  
**Stage**: M0 sanity  
**Result file**: `results/m0_sanity_latest.json`

## M0: Sanity - PASSED

Covered runs:

| Run | Purpose | Status | Key Result |
|---|---|---|---|
| R001 | per-example LoRA gradient smoke test | DONE | Mean per-sample gradient exactly matched batch gradient; `max_abs_diff = 0.0` |
| R002 | guarded projection constraint test | DONE | Protected-task halfspace constraints passed for synthetic conflicts with tasks 1 and 2 |
| R003 | runtime profile | DONE | Vanilla and SampleGuard both decreased toy eval loss; projection overhead measured |

## Key Metrics

| Metric | Value |
|---|---:|
| Vanilla loss delta | -0.0296079391 |
| SampleGuard loss delta | -0.0426752913 |
| Vanilla final accuracy | 0.5861111111 |
| SampleGuard final accuracy | 0.6333333333 |
| SampleGuard projection ratio | 0.9109375 |
| Mean conflicts per sample | 1.1828125 |
| Vanilla gradient seconds | 0.0780011 |
| SampleGuard gradient seconds | 0.0795713 |
| SampleGuard projection seconds | 0.2016196 |

## Interpretation

The M0 implementation sanity gate passes:

- Per-example LoRA gradient plumbing is mathematically consistent in the toy NumPy implementation.
- Guarded projection satisfies the intended halfspace constraints.
- The full toy training loop runs end-to-end and writes parseable JSON results.

Important caveat: SampleGuard improves average toy loss/accuracy in this seed but hurts task 1. This is acceptable for M0 because M0 tests mechanics, not the scientific claim. It reinforces that future stages must use worst-task score and negative transfer rate as decisive metrics.

## Ready for Next Stage

Ready for M1 implementation:

1. Add PyTorch/HuggingFace implementation path.
2. Create instruction-format GLUE/SuperGLUE data pipeline.
3. Implement vanilla LoRA, PCGrad, and Ortho-LoRA baselines for small-model controlled experiments.

## M1: Ortho-LoRA Reproduction - IN PROGRESS

**Date**: 2026-06-23  
**Status file**: `refine-logs/ORTHO_LORA_REPRO_STATUS.md`

Implemented a RoBERTa-base GLUE reproduction path for the Ortho-LoRA paper:

- `experiments/m1/train_glue_lora.py`
- `experiments/m1/run_ortho_lora_suite.py`
- `scripts/run_ortho_lora_suite.ps1`

Completed checks:

| Check | Result Path | Status | Interpretation |
|---|---|---|---|
| tiny random RoBERTa smoke | `results/m1/smoke_20260623_003349/suite_summary.json` | PASSED | Joint, Ortho, and SampleGuard code paths run end-to-end |
| RoBERTa-base Ortho micro | `results/m1/roberta_micro_ortho/metrics.json` | PASSED | real backbone runs on CUDA |
| RoBERTa-base SampleGuard micro | `results/m1/roberta_micro_sampleguard/metrics.json` | PASSED | per-sample projection path runs on CUDA |
| RoBERTa-base pilot | `results/m1/pilot_roberta/full_ortho_lora_20260623_005015/suite_summary.json` | PASSED | 20-step pilot validates logging and overhead, not quality |

Full background suite launched:

- `results/m1/full_background_20260623_005256`
- Process id at launch: `41596`
- Current first run: `ORIG_SINGLE_MNLI_R8`

Important caveat: full results are not complete yet. The pilot is intentionally too short to decide whether SampleGuard beats Ortho-LoRA.

### Full Suite Monitor Snapshot - 2026-06-23 08:48

Completed:

| Run | Avg Primary | Worst Primary | Notes |
|---|---:|---:|---|
| ORIG_SINGLE_MNLI_R8 | 0.8737 | 0.8737 | single-task MNLI |
| ORIG_SINGLE_QQP_R8 | 0.8719 | 0.8719 | single-task QQP |
| ORIG_SINGLE_SST2_R8 | 0.9335 | 0.9335 | single-task SST-2 |
| ORIG_JOINT_R4 | 0.8762 | 0.8344 | full multi-task rank 4 |
| ORIG_ORTHO_R4 | 0.8761 | 0.8353 | projection path exercised; slight worst-task gain only |
| ORIG_JOINT_R8 | 0.8774 | 0.8394 | full multi-task rank 8 |

Running:

- `ORIG_ORTHO_R8`, observed at about 29 / 21050 steps.

Preliminary reading: rank-4 Ortho-LoRA did not reproduce the large reported gain in the paper on this implementation, although the projection path logged conflicts. Continue running before drawing conclusions.

### Full Suite Monitor Snapshot - 2026-06-23 09:52

`ORIG_ORTHO_R8` completed:

| Rank | Method | Avg Primary | Worst Primary | MNLI | QQP | SST-2 |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Joint-LoRA | 0.8774 | 0.8394 | 0.8559 | 0.8394 | 0.9369 |
| 8 | Ortho-LoRA | 0.8815 | 0.8400 | 0.8573 | 0.8400 | 0.9472 |

Delta:

- Average: `+0.0041` for Ortho-LoRA over Joint-LoRA.
- Worst-task: `+0.0006` for Ortho-LoRA over Joint-LoRA.

Running:

- `ORIG_JOINT_R16`, process id `43136`.

Preliminary reading: rank-8 reproduces a positive Ortho-LoRA effect, but the effect is smaller than the paper's reported table. Continue the rank sweep and SampleGuard run before making claims.

### Full Suite Final Snapshot - 2026-06-24

All 12 full-suite runs completed.

| Run | Avg | Worst | MNLI | QQP | SST-2 |
|---|---:|---:|---:|---:|---:|
| Joint r8 | 0.8774 | 0.8394 | 0.8559 | 0.8394 | 0.9369 |
| Ortho r8 | 0.8815 | 0.8400 | 0.8573 | 0.8400 | 0.9472 |
| SampleGuard r8 | 0.8816 | 0.8468 | 0.8600 | 0.8468 | 0.9381 |

Key result:

- SampleGuard r8 slightly improves average over Ortho r8: `+0.0001`.
- SampleGuard r8 improves worst-task/QQP over Ortho r8: `+0.0068`.
- SampleGuard r8 loses SST-2 relative to Ortho r8: `-0.0092`.
- SampleGuard considered `4,041,324` group-sample gradient units and projected `75.34%`.

Current conclusion:

The single-seed run suggests SampleGuard is promising for worst-task robustness, especially QQP, but does not yet justify a strong average-score superiority claim over Ortho-LoRA. More seeds and ablations are required.
