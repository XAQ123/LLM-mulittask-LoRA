# Experiment Plan

**Problem**: Multi-task LoRA/QLoRA fine-tuning of LLMs suffers from negative transfer because a shared low-rank adapter receives conflicting updates from heterogeneous tasks.  
**Method Thesis**: SampleGuard-LoRA mitigates negative transfer by detecting sample-to-task gradient conflicts online and projecting only harmful sample update components while preserving source-task progress.  
**Date**: 2026-06-16  

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|---|---|---|---|
| C1: Sample-level guarded projection reduces negative transfer beyond task-level methods | This is the dominant paper claim | Better worst-task score and lower negative transfer rate than vanilla LoRA, PCGrad/CAGrad, and Ortho-LoRA on the same backbone/tasks | B1, B2 |
| C2: The gain comes from online sample-to-task correction, not from data filtering or task balancing | Prevents reviewers from dismissing the method as LESS/GIST-style selection | Beats or complements gradient-similarity filtering/reweighting under matched data/compute | B3 |
| C3: LoRA-aware geometry and source-task preservation are necessary design choices | Defends method details and simplicity | Ablations show parameter-only/no-preserve variants are weaker or less stable | B4 |

## Paper Storyline

- Main paper must prove:
  - SampleGuard-LoRA improves worst-task and negative-transfer metrics in multi-task LoRA.
  - It beats task-level projection and sample filtering/reweighting baselines.
  - Its diagnostics show sparse sample-level interference.
- Appendix can support:
  - More LoRA ranks and additional task counts.
  - Extra OOD tasks such as MMLU/BBH subsets.
  - More projection threshold sensitivity.
- Experiments intentionally cut:
  - Full-parameter LLaMA2-7B fine-tuning.
  - Huge FLAN-scale training.
  - Human evaluation before automatic metrics show clear gains.

## Experiment Blocks

### Block 0: Implementation Sanity

- **Claim tested**: None; de-risks implementation.
- **Why this block exists**: Per-example LoRA gradients and projection are the main engineering risk.
- **Dataset / split / task**: 3 tiny instruction-format tasks, 200 examples/task.
- **Compared systems**: vanilla LoRA vs SampleGuard-LoRA on a toy run.
- **Metrics**: gradient cosine correctness, projection constraint satisfaction, overfit loss, runtime overhead.
- **Setup details**: TinyLlama-1.1B or OPT-350M/1.3B, LoRA rank 4/8, sequence length 256.
- **Success criterion**: constraints numerically satisfied; training loss decreases; overhead measured.
- **Failure interpretation**: fix implementation before scientific runs.
- **Table / figure target**: appendix implementation validation.
- **Priority**: MUST-RUN.

### Block 1: Controlled Multi-Task GLUE/SuperGLUE

- **Claim tested**: C1.
- **Why this block exists**: Fast controlled benchmark; comparable to Ortho-LoRA's GLUE-style setup.
- **Dataset / split / task**: SST-2, QQP/MRPC, MNLI/QNLI/RTE, BoolQ/CB/WiC in instruction format.
- **Compared systems**:
  - single-task LoRA
  - vanilla multi-task LoRA
  - task-balanced LoRA
  - PCGrad
  - CAGrad
  - Ortho-LoRA
  - SampleGuard-LoRA
- **Metrics**: average normalized score, worst-task score, negative transfer rate, per-task delta vs vanilla.
- **Setup details**: TinyLlama-1.1B or OPT-1.3B for fast iteration; LoRA rank 8/16; 3 seeds.
- **Success criterion**: SampleGuard-LoRA improves worst-task score over Ortho-LoRA and vanilla LoRA without hurting average score.
- **Failure interpretation**: if only average improves, claim must shift toward robustness; if Ortho-LoRA wins, sample-level projection may need better task reference gradients.
- **Table / figure target**: Main Table 1.
- **Priority**: MUST-RUN.

### Block 2: Main 7B SuperNI Experiment

- **Claim tested**: C1.
- **Why this block exists**: This is the user-intended LLM setting and the strongest external validity evidence.
- **Dataset / split / task**: Super-NaturalInstructions 16-task and 32-task subsets, balanced 1k-2k examples/task, held-out SuperNI tasks for generalization.
- **Compared systems**:
  - vanilla QLoRA
  - task-balanced QLoRA
  - PCGrad or CAGrad on LoRA parameters
  - Ortho-LoRA
  - SampleGuard-LoRA
- **Metrics**: task-normalized average, worst-task score, negative transfer rate, held-out task score, wall-clock overhead.
- **Setup details**: LLaMA2-7B or Mistral-7B; QLoRA 4-bit; LoRA targets `q_proj,v_proj,o_proj` first; rank 16; 3 seeds if budget allows.
- **Success criterion**: lower negative transfer and better worst-task score than Ortho-LoRA with acceptable overhead.
- **Failure interpretation**: if overhead dominates, explore microbatch caching/subspace approximation; if no quality gain, method may be too noisy at 7B scale.
- **Table / figure target**: Main Table 2.
- **Priority**: MUST-RUN.

### Block 3: Online Correction vs Offline Selection

- **Claim tested**: C2.
- **Why this block exists**: LESS/GIST/GRADFILTERING are strong novelty-pressure papers.
- **Dataset / split / task**: same as Block 1 and one SuperNI 16-task setting.
- **Compared systems**:
  - gradient-similarity filtering
  - gradient-similarity reweighting
  - LESS-style target-gradient selection
  - GIST-style subspace selection if feasible
  - SampleGuard-LoRA
- **Metrics**: average score, worst-task score, retained data ratio, projected sample ratio, compute.
- **Setup details**: matched data budget and matched training steps.
- **Success criterion**: online projection beats filtering/reweighting on worst-task score, or shows complementary gains when combined.
- **Failure interpretation**: if filtering matches projection, frame contribution as online alternative with diagnostics, not performance breakthrough.
- **Table / figure target**: Main Table 3 or Appendix Table A2.
- **Priority**: MUST-RUN.

### Block 4: Method Ablations

- **Claim tested**: C3.
- **Why this block exists**: Defends each nontrivial design choice.
- **Dataset / split / task**: GLUE/SuperGLUE controlled setting + SuperNI 16-task subset.
- **Compared systems**:
  - no source-task preservation
  - current-batch reference only
  - EMA reference
  - hard projection
  - soft projection
  - parameter-space projection
  - induced `Delta W` projection
  - GIST-style subspace projection approximation
- **Metrics**: average score, worst-task score, projection ratio, projection norm, conflict rate.
- **Setup details**: LoRA rank 8/16; tau in `{0, 0.05, 0.1}`; gamma in `{0.25, 0.5, 1.0}`.
- **Success criterion**: final method is not dominated by simpler deletion variants.
- **Failure interpretation**: remove unused complexity; simplify paper.
- **Table / figure target**: Ablation Table 4.
- **Priority**: MUST-RUN.

### Block 5: Conflict Diagnostics

- **Claim tested**: C1 and C2.
- **Why this block exists**: The paper needs evidence that sample-level conflict is real and sparse.
- **Dataset / split / task**: SuperNI 16-task and one controlled GLUE mixture.
- **Compared systems**: vanilla LoRA vs SampleGuard-LoRA.
- **Metrics**: sample-to-task conflict matrix, percentage of samples projected, task-pair conflict heatmap, cosine distribution before/after projection.
- **Setup details**: log every N steps; aggregate by task pair and instruction type.
- **Success criterion**: harmful updates are concentrated in a minority of samples/task pairs, and SampleGuard-LoRA reduces negative cosine mass.
- **Failure interpretation**: if conflicts are dense, task-level methods may be sufficient.
- **Table / figure target**: Figure 2/3.
- **Priority**: MUST-RUN.

### Block 6: OOD Generalization

- **Claim tested**: supporting generalization only.
- **Why this block exists**: Shows method does not overfit seen tasks.
- **Dataset / split / task**: held-out SuperNI tasks, BBH subset, optional MMLU subset.
- **Compared systems**: vanilla QLoRA, Ortho-LoRA, SampleGuard-LoRA.
- **Metrics**: held-out average, BBH accuracy/exact match depending task.
- **Setup details**: no additional tuning.
- **Success criterion**: no degradation relative to vanilla and preferably improvement over task-level baselines.
- **Failure interpretation**: if OOD degrades, frame method as in-distribution multi-task robustness.
- **Table / figure target**: Appendix or small main table if strong.
- **Priority**: NICE-TO-HAVE.

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|---|---|---|---|---|---|
| M0 | Verify per-example LoRA gradient and projection | R001-R003 | Projection constraints pass and loss decreases | 2-6 GPU-hours | gradient extraction too slow |
| M1 | Establish baselines on controlled tasks | R004-R009 | Vanilla/PCGrad/Ortho-LoRA reproduced | 20-60 GPU-hours | baseline mismatch |
| M2 | Run SampleGuard-LoRA on controlled tasks | R010-R014 | Worst-task improves over Ortho-LoRA | 20-80 GPU-hours | noisy per-sample gradients |
| M3 | Test offline selection/reweighting baselines | R015-R018 | Online projection is distinct from filtering | 20-60 GPU-hours | filtering performs equally well |
| M4 | 7B SuperNI main result | R019-R026 | Improvement holds on 16/32 tasks | 100-300 GPU-hours | compute budget |
| M5 | Ablations and diagnostics | R027-R036 | design choices justified | 50-150 GPU-hours | too many variants |
| M6 | OOD appendix | R037-R040 | no major generalization regression | 10-30 GPU-hours | weak signal |

## Compute and Data Budget

- **Minimum publishable budget**: about 150-250 GPU-hours if using one 24-48GB GPU and a compact 7B setup.
- **Stronger budget**: 400-700 GPU-hours for 3 seeds on all key baselines.
- **Data preparation needs**:
  - instruction-format GLUE/SuperGLUE converter
  - SuperNI task subset selector
  - metric normalization script
- **Human evaluation needs**: none initially; optional only if generative task metrics are inconclusive.
- **Biggest bottleneck**: per-example LoRA gradient overhead on 7B models.

## Risks and Mitigations

- **Risk**: Ortho-LoRA wins or matches SampleGuard-LoRA.  
  **Mitigation**: focus on regimes with sparse sample conflict and show complementarity.

- **Risk**: LESS/GIST-style filtering matches performance.  
  **Mitigation**: report online correction benefits: no fixed subset, task-pair diagnostics, adaptive behavior, preserved data diversity.

- **Risk**: Parameter-space projection is geometrically unstable.  
  **Mitigation**: add induced `Delta W` and subspace-projection ablations.

- **Risk**: Per-example gradients are too slow.  
  **Mitigation**: start with microbatch implementation, then approximate with low-rank random projections or task reference subspace.

## Final Checklist

- [ ] Main paper tables are covered.
- [ ] Novelty is isolated against Ortho-LoRA and LESS/GIST/GRADFILTERING.
- [ ] Simplicity is defended with deletion studies.
- [ ] The LLM/LoRA setting is justified by 7B QLoRA experiments.
- [ ] Nice-to-have runs are separated from must-run runs.

