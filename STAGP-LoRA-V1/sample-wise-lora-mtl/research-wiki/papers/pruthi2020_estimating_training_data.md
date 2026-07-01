---
type: paper
node_id: paper:pruthi2020_estimating_training_data
title: "Estimating Training Data Influence by Tracing Gradient Descent"
authors: ["Garima Pruthi", "Frederick Liu", "Mukund Sundararajan", "Satyen Kale"]
year: 2020
venue: "arXiv"
external_ids:
  arxiv: "2002.08484"
  doi: null
  s2: null
tags: []
added: 2026-06-16T15:11:28Z
---

# Estimating Training Data Influence by Tracing Gradient Descent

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

> We introduce a method called TracIn that computes the influence of a training example on a prediction made by the model. The idea is to trace how the loss on the test point changes during the training process whenever the training example of interest was utilized. We provide a scalable implementation of TracIn via: (a) a first-order gradient approximation to the exact computation, (b) saved checkpoints of standard training procedures, and (c) cherry-picking layers of a deep neural network. In contrast with previously proposed methods, TracIn is simple to implement; all it needs is the ability to work with gradients, checkpoints, and loss functions. The method is general. It applies to any machine learning model trained using stochastic gradient descent or a variant of it, agnostic of architecture, domain and task. We expect the method to be widely useful within processes that study and improve training data.

