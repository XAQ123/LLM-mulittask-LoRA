---
type: paper
node_id: paper:longpre2023_flan_collection_designing
title: "The Flan Collection: Designing Data and Methods for Effective Instruction Tuning"
authors: ["Shayne Longpre", "Le Hou", "Tu Vu", "Albert Webson", "Hyung Won Chung", "Yi Tay", "Denny Zhou", "Quoc V. Le", "Barret Zoph", "Jason Wei", "Adam Roberts"]
year: 2023
venue: "arXiv"
external_ids:
  arxiv: "2301.13688"
  doi: null
  s2: null
tags: []
added: 2026-06-16T15:11:28Z
---

# The Flan Collection: Designing Data and Methods for Effective Instruction Tuning

## One-line thesis
_TODO: fill in after reading._

## Problem / Gap
_TODO._

## Method
_TODO._

## Key Results
_TODO._

## Assumptions
_TODO._

## Limitations / Failure Modes
_TODO._

## Reusable Ingredients
_TODO._

## Open Questions
_TODO._

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
_TODO._

## Abstract (original)

> We study the design decisions of publicly available instruction tuning methods, and break down the development of Flan 2022 (Chung et al., 2022). Through careful ablation studies on the Flan Collection of tasks and methods, we tease apart the effect of design decisions which enable Flan-T5 to outperform prior work by 3-17%+ across evaluation settings. We find task balancing and enrichment techniques are overlooked but critical to effective instruction tuning, and in particular, training with mixed prompt settings (zero-shot, few-shot, and chain-of-thought) actually yields stronger (2%+) performance in all settings. In further experiments, we show Flan-T5 requires less finetuning to converge higher and faster than T5 on single downstream tasks, motivating instruction-tuned models as more computationally-efficient starting checkpoints for new tasks. Finally, to accelerate research on instruction tuning, we make the Flan 2022 collection of datasets, templates, and methods publicly available at https://github.com/google-research/FLAN/tree/main/flan/v2.

