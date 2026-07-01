# SampleGuard-LoRA 叙事报告

## 研究背景

大模型多任务微调常见目标是在一个 backbone 上同时学习多个任务，例如用 LLaMA2-7B 或 Mistral-7B 作为基础模型，再通过 LoRA/QLoRA 训练一个共享 adapter。这样可以降低存储和部署成本，但多任务学习存在典型负迁移：一个任务的训练样本可能推动共享参数朝着损害另一个任务的方向更新。

LoRA 将每层权重更新限制为低秩矩阵 `Delta W = B A`。这种低秩结构让训练更高效，也让冲突更敏感：多个任务都必须挤在同一个低维 adapter 子空间里，如果任务之间的梯度方向相反，低秩 adapter 不一定有足够容量同时容纳它们。

## 现有工作边界

经典多任务优化方法包括 GradNorm、MGDA、PCGrad 和 CAGrad。它们通常在任务平均梯度层面处理冲突。最近的 Ortho-LoRA 已经把这个思想推进到 LoRA 多任务场景，在 LoRA 子空间里对冲突任务梯度做正交投影。因此，本项目不能声称“首次提出 LoRA 多任务梯度投影”。

本项目的可行创新点是从任务级进一步下沉到样本级：不是判断“任务 2 是否伤害任务 1”，而是判断“任务 2 中哪个样本的 LoRA 更新会伤害任务 1”。这种样本级归因可以带来更细粒度的干预，也可以产生更有解释性的冲突矩阵。

## 研究问题

核心问题是：

> 在 LLM 多任务 LoRA/QLoRA 微调中，能否将负迁移归因到单个训练样本，并只投影该样本对被保护任务有害的梯度分量，同时保留它对来源任务的有效更新？

## 方法概要

方法暂命名为 SampleGuard-LoRA。

对每个训练样本 `i`，只计算 LoRA 参数上的 per-sample gradient `g_i`。对每个任务 `t`，维护一个 EMA 形式的任务参考梯度 `m_t`。样本对任务的冲突分数为：

```text
c(i,t) = <g_i, m_t> / (||g_i|| ||m_t|| + eps)
```

如果样本来自任务 `s`，且对另一个任务 `u` 满足 `c(i,u) < -tau`，则认为它对任务 `u` 有负迁移风险。此时对 `g_i` 做 guarded projection：

```text
min_h ||h - g_i||^2
s.t. <h, q_u> >= -epsilon_u, for harmful target tasks u
     <h, q_s> >= rho * max(<g_i, q_s>, 0)
```

第一组约束削弱对被保护任务的负方向，第二组约束保留对来源任务的正方向。

## 实验设计

第一阶段做可控小实验，使用 T5-base、OPT-1.3B 或 TinyLlama-1.1B，在 GLUE/SuperGLUE instruction format 上验证 per-sample LoRA gradient 和投影逻辑。

第二阶段做主实验，使用 LLaMA2-7B 或 Mistral-7B + QLoRA，在 Super-NaturalInstructions 的 16/32 个任务子集上训练，并在 held-out SuperNI tasks、BBH subset 或 MMLU subset 上测试泛化。

对比方法包括：

- Single-task LoRA。
- Vanilla multi-task LoRA/QLoRA。
- Task-balanced LoRA。
- GradNorm。
- MGDA。
- PCGrad。
- CAGrad。
- Ortho-LoRA。
- Separate LoRA + adapter merge。
- Gradient-similarity sample filtering/reweighting。

主要指标包括平均任务分数、最差任务分数、负迁移率、样本冲突率、投影比例、投影范数比例、任务对冲突矩阵和训练开销。

## 预期贡献

1. 提出 LLM 多任务 LoRA 微调中的样本级冲突归因方法。
2. 提出 task-conditioned guarded projection，在削弱跨任务负迁移的同时保留来源任务学习信号。
3. 分析 LoRA 参数空间投影和 induced `Delta W` 投影的差异。
4. 提供样本-任务冲突诊断，解释哪些样本或任务组造成多任务负迁移。

## 当前不能声称的内容

在没有实验结果前，不能声称：

- 方法已经优于 Ortho-LoRA。
- 方法能稳定提升所有任务。
- 方法能保证无负迁移。
- 方法是首个 LoRA 多任务梯度投影方法。

## 下一步

最优先的工作是实现 Stage A 的小规模训练闭环，确认 per-sample LoRA gradient 的计算成本、投影数值稳定性和日志格式。得到第一批实验结果后，应运行 ARIS 的 `/result-to-claim` 判断哪些论文 claim 可以成立，再用 `/paper-write` 扩写正式稿。

