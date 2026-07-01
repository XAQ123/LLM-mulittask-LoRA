# Novelty Check Report

## Proposed Method

SampleGuard-LoRA is an online training method for multi-task LoRA/QLoRA fine-tuning. It computes per-example LoRA gradients, detects whether a sample from one task conflicts with reference gradients of other tasks, and projects only the harmful component while preserving useful source-task alignment.

## Core Claims

1. **C1: Sample-level cross-task conflicts are sparse and measurable in multi-task LoRA.**  
   Novelty: **MEDIUM**.  
   Closest: LESS, GIST, GRADFILTERING, Ortho-LoRA.  
   Rationale: Existing data selection papers use per-example gradient signals, and Ortho-LoRA studies task conflict. The specific sample-to-task conflict matrix for online multi-task LoRA remains less covered.

2. **C2: Online guarded projection of individual sample gradients reduces negative transfer beyond task-level LoRA projection.**  
   Novelty: **MEDIUM-HIGH if empirically shown**.  
   Closest: PCGrad, CAGrad, Ortho-LoRA.  
   Rationale: Task-level projection exists. The differentiator is online per-sample intervention plus source-task preservation. This must beat Ortho-LoRA or at least show a complementary regime.

3. **C3: Source-task preservation prevents over-projection while protecting harmed tasks.**  
   Novelty: **MEDIUM**.  
   Closest: PCGrad variants, multi-objective gradient constraints.  
   Rationale: The constraint is natural but can be useful if ablations show it matters.

4. **C4: LoRA-aware projection geometry matters for sample-level gradient surgery.**  
   Novelty: **MEDIUM**.  
   Closest: GIST, Ortho-LoRA.  
   Rationale: GIST already argues that PEFT/LoRA has coupled optimization geometry. This project can reuse that insight but must show it matters for online conflict correction.

## Closest Prior Work

| Paper | Year | Venue | Overlap | Key Difference |
|---|---:|---|---|---|
| Ortho-LoRA | 2026 | arXiv | multi-task LoRA, task gradient projection | Task-level; not sample-level online attribution |
| LESS | 2024 | arXiv | LoRA gradient similarity for influential data | Offline targeted data selection; not online conflict projection |
| GIST | 2026 | arXiv | LoRA/PEFT coupled gradient geometry | Data selection via subspace alignment; not multi-task protected projection |
| GRADFILTERING | 2026 | arXiv | per-example LoRA gradient utility | Filters data by gradient SNR; not source-task-preserving correction |
| PCGrad | 2020 | NeurIPS | gradient surgery | General task-level gradient surgery; not LoRA/sample-specific |
| CAGrad | 2021 | NeurIPS | conflict-averse gradient aggregation | Task-level update direction; not sample attribution |
| MeTA-LoRA | 2025 | arXiv | multi-task LoRA | Data-efficient two-stage adapter aggregation; not conflict projection |
| MaZO | 2025 | EMNLP/arXiv | multi-task LLM conflict under ZO | Zeroth-order parameter masking; different optimization setting |

## Overall Novelty Assessment

- **Score**: 6.5/10 currently.
- **Recommendation**: **PROCEED WITH CAUTION**.
- **Key differentiator**: online sample-to-task gradient correction, not offline data selection and not task-level gradient projection.
- **Reviewer risk**: reviewers will likely cite Ortho-LoRA for LoRA task conflict and LESS/GIST/GRADFILTERING for sample gradient influence. The paper must show why online guarded projection is more than a trivial combination.

## Suggested Positioning

Use this positioning:

> Existing multi-task gradient surgery methods operate on task averages, while recent instruction tuning data selection methods use example gradients only to choose data offline. SampleGuard-LoRA bridges these lines by performing online sample-to-task conflict correction in the LoRA adapter space, selectively projecting harmful sample updates while preserving source-task progress.

Avoid this positioning:

> We are the first to use LoRA gradients for sample attribution.

Avoid this too:

> We are the first to project LoRA gradients in multi-task learning.

## Evidence Required Before Claiming Novelty

1. Direct comparison with Ortho-LoRA.
2. Direct comparison with LESS/GIST-style sample filtering or reweighting.
3. Ablation showing source-task preservation matters.
4. Ablation showing sample-level projection is not reducible to task-level projection.
5. Diagnostic figure showing conflict is concentrated in a minority of samples.

