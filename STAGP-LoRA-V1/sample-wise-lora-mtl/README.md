# SampleGuard-LoRA Research Project

This directory contains an ARIS-style research workspace for a proposed method on
sample-wise gradient attribution and projection for multi-task LoRA fine-tuning of
large language models.

## Current Status

- Feasibility: plausible, but not yet validated experimentally.
- Key novelty boundary: task-level LoRA gradient projection is already covered by
  Ortho-LoRA (arXiv:2601.09684). This project must focus on sample-level
  attribution, selective task protection, and LoRA-parameterization-aware
  projection.
- Paper status: draft scaffold only. Experimental result tables are placeholders.

## Main Files

- `RESEARCH_BRIEF.md`: Chinese executive summary and decision.
- `docs/LITERATURE_REVIEW.md`: related work, source links, and baseline map.
- `docs/NOVELTY_CHECK.md`: claim-by-claim novelty and risk assessment.
- `docs/METHOD_PLAN.md`: method formulation and implementation plan.
- `refine-logs/EXPERIMENT_PLAN.md`: experiment design and ablations.
- `paper/main.tex`: compilable English paper draft scaffold.
- `research-wiki/`: persistent ARIS research wiki initialized for follow-up work.

## Recommended Next ARIS Steps

1. Run `/research-lit` or `/semantic-scholar` around the exact final title.
2. Run `/novelty-check` on the final method claims before investing in full runs.
3. Run `/experiment-plan` after choosing compute budget and task suite.
4. After initial results, run `/result-to-claim`, `/paper-plan`, and `/paper-write`.

