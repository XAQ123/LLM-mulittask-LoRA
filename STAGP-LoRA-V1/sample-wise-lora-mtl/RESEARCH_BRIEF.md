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

- LoRA/QLoRA 只训练 adapter 参数，参数量远小于全模型，计算 per-sample gradient 比全参数 LLaMA2-7B 更现实。
- 多任务梯度冲突已有成熟基础，例如 PCGrad、CAGrad、MGDA、GradNorm，可以作为理论和实验基线。
- LLM 指令多任务数据集充足，例如 Super-NaturalInstructions、FLAN/P3、GLUE/SuperGLUE instruction format。

主要风险：

- **新颖性风险**：Ortho-LoRA 已经覆盖“LoRA task-gradient orthogonal projection”。
- **计算成本风险**：对 LLaMA2-7B 做 per-sample gradient 仍然昂贵，需要只对 LoRA 参数做 microbatch 或 torch.func/Opacus 风格实现。
- **噪声风险**：单样本梯度方差很大，必须使用 task reference gradient 的 EMA、阈值和软投影。
- **LoRA 参数化风险**：直接投影 `A/B` 参数梯度会受 `B S, S^{-1} A` 缩放等价性的影响，最好加入 induced `delta W = B delta A + delta B A` 方向的 ablation。

## 推荐论文贡献

1. **Sample-level conflict attribution**：定义样本 `i` 对任务 `t` 的冲突分数，而不是只比较任务平均梯度。
2. **Task-conditioned guarded projection**：当样本来自任务 `s` 且伤害任务 `u` 时，只对违反保护约束的分量做投影，同时约束保留对任务 `s` 的正向贡献。
3. **LoRA-aware projection space**：比较参数空间投影与 induced weight-update 空间投影，讨论 LoRA `BA` 双线性参数化的影响。
4. **Interference diagnostics**：输出样本-任务冲突矩阵、被投影比例、负迁移率、worst-task improvement，而不仅仅报告平均分。

## 最小可验证实验

第一阶段建议不要直接冲 LLaMA2-7B 全量多任务。更稳妥路线：

1. **调试实验**：OPT-1.3B/TinyLlama/T5-base + LoRA，在 GLUE/SuperGLUE instruction format 上验证梯度计算和投影逻辑。
2. **主实验**：LLaMA2-7B 或 Mistral-7B + QLoRA，在 Super-NaturalInstructions 16/32 任务子集上训练。
3. **泛化实验**：在 held-out SuperNI tasks、BBH subset 或 MMLU subset 上测零样本/少样本泛化。

## 最重要 baseline

- Vanilla multi-task LoRA/QLoRA。
- Single-task LoRA：作为 per-task oracle 或上界。
- PCGrad on LoRA parameters。
- CAGrad/MGDA on task gradients。
- GradNorm 或 uncertainty weighting。
- Ortho-LoRA：必须作为强 baseline。
- Separate LoRA + adapter merge：如 linear merge/TIES/DARE 风格合并。

## 当前结论

可以推进成论文，但建议目标从“提出一种 LoRA 多任务梯度裁剪”改成：

> Sample-level attribution and guarded projection for mitigating negative transfer in multi-task LoRA fine-tuning of LLMs.

这个定位更能绕开已有工作，且实验上更容易展示你的方法为什么比任务级方法更细、更准。

