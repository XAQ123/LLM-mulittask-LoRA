# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Project Direction
# 大模型多任务 LoRA 样本级梯度投影方案简报

## 一句话判断

这个方向**可行，但需要收紧创新点**。不能把“LoRA 多任务学习中的任务梯度投影”作为核心新颖性，因为 2026 年 1 月的 Ortho-LoRA 已经明确提出在 LoRA 子空间内对冲突任务梯度做正交投影。更可行的论文定位是：

> 在 LLM 多任务 LoRA/QLoRA 微调中，先把负迁移归因到单个训练样本，再对该样本的 LoRA 更新做任务条件投影，只削弱它对被保护任务的负面方向，同时尽量保留它对来源任务的有效更新。

临时方法名：**SampleGuard-LoRA**。

## 该方法解决什么问题

多任务指令微调通常把多个任务的数据混在一起训练一个共享模型或共享 LoRA adapter。这样做节省参数和部署成本，但会产生负迁移：

- 某些任务的样本更新方向会降低另一些任务的性能。
- LoRA 的低秩瓶颈会放大冲突，因为多个任务只能共享很小的 adapter 子空间。
- 传统 PCGrad/CAGrad 等方法多数在“任务 batch 平均梯度”层面处理冲突，容易忽略具体是哪些样本造成干扰。

你的想法把冲突检测下沉到**样本级**，这正是潜在价值所在：不是粗暴地认为“任务 2 伤害任务 1”，而是识别“任务 2 中哪些样本的更新会伤害任务 1”。

## 核心可行性

可行的原因：
## Open Gaps
# Gap Map

_Field gaps with stable IDs._

## G1: Task-level LoRA projection is too coarse

Existing multi-task gradient surgery methods and Ortho-LoRA operate mainly on
task-level gradients. They may over-correct a whole task even when only a subset
of its samples conflicts with another task.

- Status: unresolved
- Linked idea: idea:sampleguard_lora
- Evidence to seek: sample-to-task conflict sparsity heatmap

## G2: Offline gradient-based instruction data selection does not correct online conflicts

LESS, GIST, and GRADFILTERING use gradient features to select useful instruction
data. They do not directly handle the training-time case where a useful sample
helps its source task but hurts a protected task.

- Status: unresolved
- Linked idea: idea:sampleguard_lora
- Evidence to seek: online projection vs filtering/reweighting comparison

## G3: LoRA projection geometry for per-example updates is under-tested

Parameter-space projection over flattened `A/B` gradients may be unstable under
LoRA's bilinear parameterization. It is unclear whether induced `Delta W` or
subspace projection is necessary for sample-level gradient surgery.

- Status: unresolved
- Linked idea: idea:samplegua
## Key Papers (25 total)
- [paper:chen2017_gradnorm_gradient_normalization] GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks
- [paper:cheng2025_metalora_dataefficient_multitask] MeTA-LoRA: Data-Efficient Multi-Task Fine-Tuning for Large Language Models
- [paper:deng2024_influential_language_data] Influential Language Data Selection via Gradient Trajectory Pursuit
- [paper:gu2024_data_selection_optimal] Data Selection via Optimal Control for Language Models
- [paper:hu2021_lora_lowrank_adaptation] LoRA: Low-Rank Adaptation of Large Language Models
- [paper:koh2017_understanding_blackbox_predictions] Understanding Black-box Predictions via Influence Functions
- [paper:li2025_gradientadaptive_policy_optimization] Gradient-Adaptive Policy Optimization: Towards Multi-Objective Alignment of Large Language Models
- [paper:liang2025_lorasculpt_sculpting_lora] LoRASculpt: Sculpting LoRA for Harmonizing General and Specialized Knowledge in Multimodal Large Language Models
- [paper:limarenko2025_gcond_gradient_conflict] GCond: Gradient Conflict Resolution via Accumulation-based Stabilization for Large-Scale Multi-Task Learning
- [paper:liu2021_conflictaverse_gradient_descent] Conflict-Averse Gradient Descent for Multi-task Learning
- [paper:longpre2023_flan_collection_designing] The Flan Collection: Designing Data and Methods for Effective Instruction Tuning
- [paper:min2026_gist_targeted_data] GIST: Targeted Data Selection for Instruction Tuning via Coupled Optimization Geometry
## Recent Relationships (10 total)
  idea:sampleguard_lora --extends--> paper:yu2020_gradient_surgery_multitask
  idea:sampleguard_lora --inspired_by--> paper:yang2026_disentangling_task_conflicts
  experiment:sampleguard_lora_main --tested_by--> idea:sampleguard_lora
  idea:sampleguard_lora --inspired_by--> paper:wang2022_supernaturalinstructions_generalization_declarative
  idea:sampleguard_lora --inspired_by--> paper:xia2024_less_selecting_influential
  idea:sampleguard_lora --inspired_by--> paper:min2026_gist_targeted_data
  idea:sampleguard_lora --inspired_by--> paper:yuan2026_uncertaintyaware_gradient_signaltonoise
  claim:sampleguard_core_claims --tested_by--> experiment:sampleguard_lora_main
  idea:sampleguard_lora --tested_by--> experiment:m0_sanity_numpy
  experiment:m0_sanity_numpy --supports--> claim:sampleguard_core_claims
