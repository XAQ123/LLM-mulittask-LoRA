# Ortho-LoRA Reproduction Audit

**Date**: 2026-06-23  
**Primary source**: arXiv:2601.09684, `literature/2601.09684.pdf`  
**Paper**: "Disentangling Task Conflicts in Multi-Task LoRA via Orthogonal Gradient Projection"

## Source Facts Extracted From The Paper

- Backbone: RoBERTa-base, 125M parameters.
- Tasks: GLUE MNLI, QQP, and SST-2.
- Metrics: MNLI accuracy, QQP F1, SST-2 accuracy, plus average score.
- LoRA placement: query and value projection matrices in attention layers.
- Main LoRA setting: rank `r=8`, alpha `16`, dropout `0.1`.
- Training: 10 epochs, batch size 32 per task, AdamW, learning rate `5e-4`, linear decay.
- Original baselines: Single-Task LoRA, Joint-LoRA, Ortho-LoRA.
- Reported main table:
  - Single-Task LoRA: MNLI 87.4, QQP 88.1, SST-2 94.2, Avg 89.9.
  - Joint-LoRA: MNLI 85.9, QQP 86.5, SST-2 92.8, Avg 88.4.
  - Ortho-LoRA: MNLI 87.1, QQP 87.9, SST-2 93.9, Avg 89.6.
- Reported rank ablation:
  - r=4: Joint 87.8, Ortho 89.1.
  - r=8: Joint 88.4, Ortho 89.6.
  - r=16: Joint 88.9, Ortho 89.8.
  - r=32: Joint 89.2, Ortho 89.9.
- Runtime note: Ortho-LoRA requires per-task backward passes and is reported as about 1.4x wall-clock time of Joint-LoRA.

## Reproduction Decisions In This Repository

- The implementation uses a shared RoBERTa encoder with LoRA adapters and one classifier head per GLUE task. This is necessary because MNLI has 3 labels while QQP and SST-2 have 2 labels.
- Joint-LoRA averages task losses over balanced per-task mini-batches.
- Ortho-LoRA computes one backward pass per task, projects LoRA gradients separately for `lora_A` and `lora_B`, then averages the projected task gradients.
- Classifier heads are updated with the average unprojected task gradients. The paper does not specify classifier-head projection.
- SampleGuard-LoRA uses the same model and data path, but computes per-sample LoRA gradients for a configurable number of samples per task per step and projects them against EMA task reference gradients.
- `pcgrad` is implemented as an optional global LoRA-gradient baseline, but it is not one of the Ortho-LoRA paper's main baselines.

## Known Gaps

- I found no official Ortho-LoRA code link in the arXiv page or the paper text. The implementation is therefore a from-paper reproduction.
- Exact random seeds, warmup schedule, optimizer epsilon, weight decay, classifier-head details, and multi-task batch cycling policy are not fully specified in the paper.
- Full reproduction on the local RTX 5070 12GB is expected to be long-running. It is feasible for RoBERTa-base GLUE, but the earlier 7B SuperNI plan is not feasible as a single-session local run without a larger GPU budget.

## Entry Points

- Smoke test:
  - `.\scripts\run_ortho_lora_suite.ps1 -Suite smoke -ModelName hf-internal-testing/tiny-random-roberta -Epochs 1 -BatchSize 4 -EvalBatchSize 8`
- Full Ortho-LoRA reproduction:
  - `.\scripts\run_ortho_lora_suite.ps1 -Suite full_ortho_lora -ModelName roberta-base -Epochs 10 -BatchSize 32 -EvalBatchSize 64`
- Direct single run:
  - `conda run -n llama python experiments\m1\train_glue_lora.py --method ortho_lora --tasks mnli qqp sst2 --model-name roberta-base --output-dir results\m1\manual_ortho_r8 --lora-rank 8`
