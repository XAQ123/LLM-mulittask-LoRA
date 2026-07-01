---
type: experiment
node_id: experiment:sampleguard_lora_main
title: "SampleGuard-LoRA main experiment plan"
status: "planned"
tags: ["superni", "glue", "qlora", "negative-transfer"]
created: 2026-06-16
---

# SampleGuard-LoRA Main Experiment Plan

## Stage A

Debug per-sample LoRA gradient collection and projection on a small model with
instruction-format GLUE/SuperGLUE tasks.

## Stage B

Run LLaMA2-7B or Mistral-7B with QLoRA on 16/32 Super-NaturalInstructions tasks.

## Baselines

- Vanilla multi-task LoRA.
- Task-balanced LoRA.
- Single-task LoRA.
- PCGrad.
- CAGrad.
- MGDA.
- GradNorm.
- Ortho-LoRA.
- Separate LoRA plus adapter merge.

## Primary Metrics

- Average task score.
- Worst-task score.
- Negative transfer rate.
- Projection overhead.
- Conflict and projection diagnostics.

## Current Blockers

- Need implementation of per-sample LoRA gradients.
- Need compute budget and model license decision.
- Need Ortho-LoRA implementation or faithful reproduction.

