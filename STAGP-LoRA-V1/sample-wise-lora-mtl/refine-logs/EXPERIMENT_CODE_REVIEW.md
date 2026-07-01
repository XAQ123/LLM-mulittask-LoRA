# Experiment Code Review

**Date**: 2026-06-17  
**Scope**: M0 NumPy sanity implementation  
**Route**: local-only review. Sub-agent review was not used because the current tool policy only permits sub-agents when the user explicitly requests delegation.

## Files Reviewed

- `src/sampleguard_lora/projection.py`
- `src/sampleguard_lora/toy_lora.py`
- `experiments/sanity/run_m0_sanity.py`

## Checklist

| Check | Verdict | Notes |
|---|---|---|
| Implements projection described in method plan | PASS | Halfspace projection supports protected task constraints and source-task preservation |
| Hyperparameters exposed | PARTIAL | Seed/steps/out-dir are CLI args; lr/tau/rho are fixed defaults for M0 |
| Evaluation uses ground truth | PASS | Toy labels are generated from task directions and metrics compare against labels |
| Reproducibility | PASS | Random seeds are controlled |
| Results parseable | PASS | JSON results written to timestamped and latest files |
| Runtime profile included | PASS | Gradient/projection/update seconds recorded |

## Non-blocking Issues

- M0 uses NumPy rather than PyTorch; this is intentional because the current ARIS Python environment lacks torch.
- Projection ratio is very high in the toy conflict setup, so future M1 experiments should tune `tau`, `rho`, and soft projection strength.
- Average metrics can improve while a task is harmed; M1 must prioritize worst-task score and negative transfer rate.

## Deployment Decision

M0 sanity passed. Proceed to M1 implementation, but do not interpret M0 as scientific evidence.

