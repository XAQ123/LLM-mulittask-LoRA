---
type: paper
node_id: paper:wang2022_supernaturalinstructions_generalization_declarative
title: "Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks"
authors: ["Yizhong Wang", "Swaroop Mishra", "Pegah Alipoormolabashi", "Yeganeh Kordi", "Amirreza Mirzaei", "Anjana Arunkumar", "Arjun Ashok", "Arut Selvan Dhanasekaran", "Atharva Naik", "David Stap", "Eshaan Pathak", "Giannis Karamanolakis", "Haizhi Gary Lai", "Ishan Purohit", "Ishani Mondal", "Jacob Anderson", "Kirby Kuznia", "Krima Doshi", "Maitreya Patel", "Kuntal Kumar Pal", "Mehrad Moradshahi", "Mihir Parmar", "Mirali Purohit", "Neeraj Varshney", "Phani Rohitha Kaza", "Pulkit Verma", "Ravsehaj Singh Puri", "Rushang Karia", "Shailaja Keyur Sampat", "Savan Doshi", "Siddhartha Mishra", "Sujan Reddy", "Sumanta Patro", "Tanay Dixit", "Xudong Shen", "Chitta Baral", "Yejin Choi", "Noah A. Smith", "Hannaneh Hajishirzi", "Daniel Khashabi"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2204.07705"
  doi: null
  s2: null
tags: []
added: 2026-06-16T15:11:27Z
---

# Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks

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

> How well can NLP models generalize to a variety of unseen tasks when provided with task instructions? To address this question, we first introduce Super-NaturalInstructions, a benchmark of 1,616 diverse NLP tasks and their expert-written instructions. Our collection covers 76 distinct task types, including but not limited to classification, extraction, infilling, sequence tagging, text rewriting, and text composition. This large and diverse collection of tasks enables rigorous benchmarking of cross-task generalization under instructions -- training models to follow instructions on a subset of tasks and evaluating them on the remaining unseen ones. Furthermore, we build Tk-Instruct, a transformer model trained to follow a variety of in-context instructions (plain language task definitions or k-shot examples). Our experiments show that Tk-Instruct outperforms existing instruction-following models such as InstructGPT by over 9% on our benchmark despite being an order of magnitude smaller. We further analyze generalization as a function of various scaling parameters, such as the number of observed tasks, the number of instances per task, and model sizes. We hope our dataset and model facilitate future progress towards more general-purpose NLP models.

