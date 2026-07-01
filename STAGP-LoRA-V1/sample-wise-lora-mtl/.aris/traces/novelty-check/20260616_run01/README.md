# Novelty Check Trace

**Date**: 2026-06-16  
**Route**: local main-agent review only.  
**Reason sub-agent was not used**: current tool policy allows sub-agents only when the user explicitly requests delegation/sub-agents. The user requested ARIS skills, so this trace records the local novelty-check evidence and decision.

## Searched Claims

1. Sample-level conflict attribution for multi-task LoRA.
2. Online projection of harmful per-example LoRA gradients.
3. Source-task-preserving guarded projection.
4. LoRA-aware projection geometry.

## Closest Papers

- Ortho-LoRA: arXiv:2601.09684.
- LESS: arXiv:2402.04333.
- GIST: arXiv:2602.18584.
- GRADFILTERING: arXiv:2601.13697.
- MeTA-LoRA: arXiv:2510.11598.
- MaZO: arXiv:2502.11513.

## Final Decision

Proceed with caution. The method is not novel as "LoRA gradient projection" or "sample gradient attribution", but remains potentially novel as online sample-to-task conflict correction with source-task-preserving projection in multi-task LoRA/QLoRA.

