---
type: idea
node_id: idea:sampleguard_lora
title: "SampleGuard-LoRA"
status: "proposal"
tags: ["multi-task-learning", "lora", "llm", "gradient-surgery", "data-attribution"]
created: 2026-06-16
---

# SampleGuard-LoRA

## One-line Idea

Attribute multi-task LoRA interference to individual training examples, then
project only the harmful component of each example's adapter gradient while
preserving useful source-task progress.

## Problem

Shared LoRA adapters reduce deployment cost in multi-task LLM fine-tuning, but
heterogeneous tasks can induce conflicting updates. Task-level gradient surgery
can miss the case where only a subset of samples from a source task harms a
protected task.

## Core Method

Maintain task reference gradients over LoRA parameters, compute each sample's
cosine similarity to each task reference, and project a sample gradient only
when it violates a protected-task constraint.

## Novelty Boundary

Task-level LoRA gradient projection is covered by Ortho-LoRA. This idea should
be positioned around sample-level attribution, selective guarded projection, and
diagnostics.

## Key Hypothesis

Sample-level guarded projection improves worst-task performance and reduces
negative transfer beyond task-level gradient projection under similar LoRA rank
and compute.

## Required Evidence

- Direct comparison with Ortho-LoRA.
- Sample conflict matrix showing sparse harmful sample subsets.
- Ablation of source-task preservation.
- Main result on Super-NaturalInstructions or a comparable instruction dataset.

