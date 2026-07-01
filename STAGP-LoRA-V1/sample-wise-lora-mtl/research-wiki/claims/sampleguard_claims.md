---
type: claim
node_id: claim:sampleguard_core_claims
title: "SampleGuard-LoRA core claims"
status: "planned"
tags: ["sampleguard-lora", "negative-transfer", "multi-task-lora"]
created: 2026-06-16
---

# SampleGuard-LoRA Core Claims

## C1

Sample-level guarded projection reduces negative transfer beyond task-level LoRA gradient surgery.

## C2

Online sample-to-task conflict correction is distinct from and stronger than offline gradient-based data filtering/reweighting in at least one multi-task setting.

## C3

Source-task preservation and LoRA-aware projection geometry are necessary for stable gains.

## Evidence Status

M0 sanity (`experiment:m0_sanity_numpy`) supports implementation feasibility only:
per-example gradients, projection constraints, and parseable result logging work
on a NumPy toy LoRA model. It does **not** validate the paper-level performance
claims.

The core claims remain planned until M1/M2 controlled and 7B experiments finish.
