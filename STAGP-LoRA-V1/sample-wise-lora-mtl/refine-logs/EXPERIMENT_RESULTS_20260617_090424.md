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

