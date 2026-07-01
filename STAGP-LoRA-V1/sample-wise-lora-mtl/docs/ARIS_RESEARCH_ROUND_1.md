# ARIS 增量研究报告 Round 1

**日期**: 2026-06-16  
**使用 skills**: `/research-lit`, `/novelty-check`, `/experiment-plan`, `/research-wiki`  
**项目**: SampleGuard-LoRA  

## 1. 本轮目标

本轮继续研究的目标不是重复已有方案，而是用 ARIS 的研究流程回答三个问题：

1. 最近 2024-2026 年是否出现了更接近本方法的工作？
2. 现有 novelty 边界是否需要调整？
3. 实验计划是否足够支持一篇严肃机器学习/AI 会议论文？

## 2. 增量检索结果

本轮检索覆盖 arXiv、Semantic Scholar 和 OpenAlex。OpenAlex 对该查询噪声较大，主要可靠结果来自 arXiv 和 Semantic Scholar。

| 论文 | 年份 | 类型 | 与本项目关系 | 关键影响 |
|---|---:|---|---|---|
| [Ortho-LoRA](https://arxiv.org/abs/2601.09684) | 2026 | multi-task LoRA projection | 最近直接竞争工作 | 已覆盖任务级 LoRA 梯度正交投影，必须作为强 baseline |
| [LESS](https://arxiv.org/abs/2402.04333) | 2024 | instruction data selection | 样本梯度相似度 | 证明 LoRA 梯度特征可用于样本影响估计；压缩“样本级归因”的 novelty |
| [GIST](https://arxiv.org/abs/2602.18584) | 2026 | targeted data selection | LoRA 优化几何 | 指出 LoRA 中 Adam 轴对齐近似会失效，强调耦合子空间；直接支持我们做 `Delta W`/子空间投影消融 |
| [GRADFILTERING](https://arxiv.org/abs/2601.13697) | 2026 | uncertainty-aware data selection | per-example gradient utility | 强化“单样本梯度 + LoRA + 指令微调”方向已有大量工作 |
| [MeTA-LoRA](https://arxiv.org/abs/2510.11598) | 2025 | multi-task LoRA | 多任务 LoRA 优化 | 可作为 data-efficient multi-task LoRA baseline |
| [MaZO](https://arxiv.org/abs/2502.11513) | 2025 | multi-task LLM fine-tuning | 参数 mask/冲突缓解 | 不是 LoRA 梯度投影，但属于多任务 LLM 冲突缓解 baseline |
| [GAPO](https://arxiv.org/abs/2507.01915) | 2025 | multi-objective LLM alignment | 多目标梯度 | 可放入相关工作，说明 LLM fine-tuning 中多目标梯度优化已被重视 |
| [LoRASculpt](https://arxiv.org/abs/2503.16843) | 2025 | LoRA conflict/forgetting | regularizer/sparse update | 可作为 LoRA harmful update / conflict regularization 相关工作 |
| [GCond](https://arxiv.org/abs/2509.07252) | 2025 | scalable gradient conflict | 通用 MTL 梯度冲突 | 可作为大模型可扩展梯度冲突处理的背景 baseline |
| [Demystifying Instruction Mixing](https://arxiv.org/abs/2312.10793) | 2023 | instruction mixture analysis | 数据混合负迁移 | 支持实验构造不同 instruction type 的冲突任务组 |

## 3. 文献图谱结论

目前相关工作形成三条线：

### A. 任务级多任务梯度冲突

PCGrad、CAGrad、MGDA、GradNorm 是经典方法；Ortho-LoRA 是 LoRA 版本的最近强工作。  
本项目不能在这一层面声称首创。

### B. 样本级梯度归因与数据选择

LESS、GIST、GRADFILTERING 都使用 per-example 或 example-level 梯度特征做 instruction tuning 数据选择。  
这会削弱“用样本梯度做归因”的新颖性，但它们主要是**离线选择/过滤数据**，不是**训练过程中对有害样本更新做在线投影修正**。

### C. LoRA 几何与 harmful update

GIST 关注 LoRA/PEFT 的耦合优化几何，LoRASculpt 关注 LoRA 引入的 harmful redundancy/forgetting。  
这提示本项目必须严肃处理 LoRA `A/B` 参数空间投影的几何问题，不能只做朴素 flatten gradient。

## 4. 更新后的 novelty 判断

原先定位：

> sample-level conflict attribution + guarded projection for multi-task LoRA.

更新后应更精确：

> online sample-to-task conflict correction for multi-task LoRA/QLoRA, using per-example adapter gradients to project only harmful update components while preserving source-task learning.

关键差异如下：

| 对比对象 | 已有工作做了什么 | 本项目必须强调什么 |
|---|---|---|
| Ortho-LoRA | 任务级 LoRA 梯度正交投影 | 样本级而非任务级；只修正有害样本，不整体投影任务 |
| LESS/GIST/GRADFILTERING | 用梯度特征选择/过滤 instruction data | 在线训练时修正梯度；不是离线选子集 |
| PCGrad/CAGrad | 任务平均梯度冲突处理 | sample-to-task conflict matrix 与 source-task preservation |
| MeTA-LoRA | few-shot task-specific adapter + shared adapter 聚合 | 不依赖先训练每任务 adapter；直接处理混合训练的负迁移 |
| MaZO/GCond | 多任务冲突/高效更新 | 本项目是 first-order LoRA adapter gradient surgery，重点在样本级解释与投影 |

## 5. 本轮建议修改论文主张

### 保留

- 多任务 LoRA/QLoRA 中存在 sample-level negative transfer。
- 用 per-example LoRA gradients 可以识别哪些样本对哪些任务产生负影响。
- Guarded projection 可以降低 worst-task regression。

### 收紧

- 不要说“首次做 LoRA 梯度投影”。
- 不要说“首次用样本梯度做 instruction tuning 归因”。
- 不要把贡献写成 data selection；要写成 online conflict correction。

### 新增

- 与 LESS/GIST/GRADFILTERING 风格的 filtering/reweighting baseline 对比。
- 增加 LoRA 几何消融：parameter-space projection vs induced `Delta W` projection vs GIST-style subspace projection。
- 增加 online vs offline 对比：相同训练预算下，投影修正是否优于预先筛数据。

## 6. 最小可投稿故事

论文最小故事应压缩为：

1. **Problem**: 共享 LoRA adapter 的多任务微调存在负迁移，任务级方法太粗。
2. **Observation**: 负迁移在样本层面高度稀疏，并非一个任务的所有样本都伤害另一个任务。
3. **Method**: SampleGuard-LoRA 用 sample-to-task gradient conflict 在线投影修正有害样本更新。
4. **Evidence**: 比 Ortho-LoRA、PCGrad/CAGrad、LESS/GIST-style filtering/reweighting 更好地提升 worst-task score 并降低 negative transfer rate。
5. **Analysis**: 冲突矩阵和投影比例证明方法确实只干预小部分有害样本。

## 7. 主要风险

- **新颖性风险**: GIST/LESS 已覆盖样本梯度影响估计；Ortho-LoRA 已覆盖 LoRA 梯度投影。
- **实验风险**: 如果只在 GLUE 上做，很容易被认为是 Ortho-LoRA 的小变体。
- **计算风险**: per-example LoRA gradients 对 7B 仍然有开销，必须报告 wall-clock 和显存。
- **方法风险**: 如果 sample-level 投影只等价于 downweighting，贡献会被削弱。

## 8. 下一步

1. 实现 Stage A：TinyLlama/OPT-1.3B + GLUE/SuperGLUE instruction format。
2. 复现 vanilla LoRA、PCGrad、Ortho-LoRA。
3. 加入 LESS/GIST-style filtering/reweighting 作为非投影样本级 baseline。
4. 再进入 LLaMA2-7B/Mistral-7B + SuperNI 主实验。

