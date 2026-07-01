---
type: experiment
node_id: experiment:m0_sanity_numpy
title: "M0 NumPy sanity check for SampleGuard-LoRA"
status: "passed"
tags: ["sampleguard-lora", "sanity", "numpy", "toy-lora"]
created: 2026-06-17
---

# M0 NumPy Sanity Check for SampleGuard-LoRA

## Purpose

Validate the mechanics of per-example LoRA gradients and guarded projection
before moving to PyTorch/HuggingFace experiments.

## Runs Covered

- R001: per-example LoRA gradient smoke test.
- R002: guarded projection constraint test.
- R003: runtime profile.

## Result

- Per-example gradient mean matched batch gradient exactly.
- Projection constraints passed on synthetic conflicts.
- Vanilla and SampleGuard both decreased toy eval loss.
- SampleGuard projection ratio was high (`0.9109375`), suggesting future
  experiments need threshold/soft-projection tuning.

## Files

- Result JSON: `results/m0_sanity_latest.json`
- Summary: `refine-logs/EXPERIMENT_RESULTS.md`

## Caveat

This is not scientific evidence for the main paper claim. It only verifies the
implementation mechanics on a toy NumPy model.

