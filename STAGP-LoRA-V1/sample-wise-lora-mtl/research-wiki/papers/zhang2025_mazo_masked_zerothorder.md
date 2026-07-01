---
type: paper
node_id: paper:zhang2025_mazo_masked_zerothorder
title: "MaZO: Masked Zeroth-Order Optimization for Multi-Task Fine-Tuning of Large Language Models"
authors: ["Zhen Zhang", "Yifan Yang", "Kai Zhen", "Nathan Susanj", "Athanasios Mouchtaris", "Siegfried Kunzmann", "Zheng Zhang"]
year: 2025
venue: "arXiv"
external_ids:
  arxiv: "2502.11513"
  doi: null
  s2: null
tags: []
added: 2026-06-16T15:32:48Z
---

# MaZO: Masked Zeroth-Order Optimization for Multi-Task Fine-Tuning of Large Language Models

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

> Large language models have demonstrated exceptional capabilities across diverse tasks, but their fine-tuning demands significant memory, posing challenges for resource-constrained environments. Zeroth-order (ZO) optimization provides a memory-efficient alternative by eliminating the need for backpropagation. However, ZO optimization suffers from high gradient variance, and prior research has largely focused on single-task learning, leaving its application to multi-task learning unexplored. Multi-task learning is crucial for leveraging shared knowledge across tasks to improve generalization, yet it introduces unique challenges under ZO settings, such as amplified gradient variance and collinearity. In this paper, we present MaZO, the first framework specifically designed for multi-task LLM fine-tuning under ZO optimization. MaZO tackles these challenges at the parameter level through two key innovations: a weight importance metric to identify critical parameters and a multi-task weight update mask to selectively update these parameters, reducing the dimensionality of the parameter space and mitigating task conflicts. Experiments demonstrate that MaZO achieves state-of-the-art performance, surpassing even multi-task learning methods designed for first-order optimization.

