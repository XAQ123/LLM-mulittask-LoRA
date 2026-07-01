# 文献综述与基线地图

## 1. 直接相关：LoRA 多任务冲突

### Ortho-LoRA

- Paper: *Disentangling Task Conflicts in Multi-Task LoRA via Orthogonal Gradient Projection*
- arXiv: https://arxiv.org/abs/2601.09684
- Published: 2026-01-14
- Relevance: 极强。该工作指出 multi-task LoRA 会因低秩约束产生负迁移，并提出在 LoRA intrinsic subspace 中对冲突任务梯度做正交投影。它在 GLUE 上报告能够缓解多任务干扰。
- Implication: 本项目不能再把“LoRA + 任务梯度正交投影”当作主贡献。必须强调：
  - 从 task-level 到 sample-level。
  - 从全局投影到 task-conditioned selective protection。
  - 从平均性能到样本归因和干扰诊断。

### LoRA

- Paper: *LoRA: Low-Rank Adaptation of Large Language Models*
- arXiv: https://arxiv.org/abs/2106.09685
- Relevance: LoRA 将权重更新写成低秩形式 `Delta W = B A`，只训练 adapter 参数。它使 LLaMA2-7B 级别模型上的 per-sample adapter gradient 变得相对可行。
- Method consequence: 直接在 `A/B` 参数梯度上做投影最容易实现，但存在双线性重参数化问题；应加入 induced `Delta W` 方向的 ablation。

## 2. 多任务梯度冲突基础

### PCGrad

- Paper: *Gradient Surgery for Multi-Task Learning*
- arXiv: https://arxiv.org/abs/2001.06782
- Core idea: 如果两个任务梯度内积为负，则将一个任务梯度投影到另一个任务梯度的法平面上。
- Relevance: 本项目的“投影式梯度裁剪”源头 baseline。

### CAGrad

- Paper: *Conflict-Averse Gradient Descent for Multi-task Learning*
- arXiv: https://arxiv.org/abs/2110.14048
- Core idea: 通过优化一个 conflict-averse 聚合方向来兼顾平均下降与冲突避免。
- Relevance: 强 baseline，尤其适合作为 task-level gradient aggregation 对照。

### MGDA

- Paper: *Multi-Task Learning as Multi-Objective Optimization*
- arXiv: https://arxiv.org/abs/1810.04650
- Core idea: 将多任务训练视作多目标优化，寻找 Pareto-stationary 更新方向。
- Relevance: 经典多目标 baseline，计算成本较高但在小任务数设置中可用。

### GradNorm

- Paper: *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks*
- arXiv: https://arxiv.org/abs/1711.02257
- Core idea: 通过平衡任务梯度范数来调整任务 loss 权重。
- Relevance: 解决任务不平衡，但不显式处理负内积冲突。

## 3. 指令多任务数据与评测

### Super-NaturalInstructions

- Paper: *Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks*
- arXiv: https://arxiv.org/abs/2204.07705
- Relevance: 最适合作为 LLM 多任务 instruction tuning 主数据源。任务多、格式统一、适合构造 seen/unseen task split。

### FLAN / Flan Collection

- FLAN paper: https://arxiv.org/abs/2109.01652
- Flan Collection: https://arxiv.org/abs/2301.13688
- Relevance: 提供大规模任务混合和 instruction tuning 设置。Flan Collection 特别强调 task balancing，对本项目实验设计有参考价值。

### T0 / P3

- Paper: *Multitask Prompted Training Enables Zero-Shot Task Generalization*
- arXiv: https://arxiv.org/abs/2110.08207
- Relevance: 用 prompt 化任务构造多任务训练，适合做 held-out task generalization。

### BIG-bench / BBH

- BIG-bench: https://arxiv.org/abs/2206.04615
- Relevance: 可作为 out-of-distribution 能力评估，而不是主要训练集。

## 4. 数据归因与样本级影响

### Influence Functions

- Paper: *Understanding Black-box Predictions via Influence Functions*
- arXiv: https://arxiv.org/abs/1703.04730
- Relevance: 经典训练数据影响分析，二阶成本高，不适合作为 LLaMA2-7B 主训练环节，但可用于理论背景。

### TracIn / TRAK

- TracIn: https://arxiv.org/abs/2002.08484
- TRAK: https://arxiv.org/abs/2303.14186
- Relevance: 用梯度相似性追踪训练样本影响。本项目可借鉴“样本梯度与目标梯度相似度”的 attribution 思路，但目标不是离线解释，而是在线修正更新。

## 5. 建议基线分组

### 训练策略基线

- Single-task LoRA per task。
- Vanilla multi-task LoRA/QLoRA。
- Task-balanced multi-task LoRA。
- Separate LoRA adapters + merge。

### 多任务优化基线

- GradNorm。
- MGDA。
- PCGrad。
- CAGrad。
- Ortho-LoRA。

### 本方法消融

- Ours without sample-level attribution: task-batch projection only。
- Ours with hard projection vs soft projection。
- Ours parameter-space projection vs induced `Delta W` projection。
- Ours with/without self-task preservation constraint。
- Ours with current-batch task gradient vs EMA reference gradient。

## 6. 论文定位建议

不建议标题写成“Orthogonal LoRA for Multi-Task LLMs”，这会和 Ortho-LoRA 太近。更建议：

- *SampleGuard-LoRA: Sample-wise Conflict Attribution and Guarded Projection for Multi-Task LLM Adaptation*
- *From Task Conflicts to Sample Conflicts: Guarded LoRA Updates for Multi-Task Instruction Tuning*
- *Sample-Level Gradient Surgery for Multi-Task LoRA Fine-Tuning of Large Language Models*

