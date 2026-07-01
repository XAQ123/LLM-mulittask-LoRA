# Calibrated SampleGuard Framework and Diagnostic Results

**Date**: 2026-06-24  
**Question**: 先在单任务上预训练以标定每个任务的正确梯度方向，再在多任务训练中判断单样本梯度是否伤害其他任务，并通过投影裁剪削弱负迁移。  
**Status**: 框架已落到代码，完成 1K-step 同预算诊断实验；当前证据显示“硬投影的预标定方向”会过度裁剪，soft 版本可用但暂未超过在线 SampleGuard。

## 1. Proposed Framework

设任务集合为 `T={mnli, qqp, sst2}`，共享 backbone + LoRA 参数为 `theta_lora`，每个任务有独立分类头。

### Phase A: 单任务预训练标定方向

1. 从同一个初始 LoRA 坐标 `theta_0` 出发，为每个任务 `t` 建一个临时单任务模型。
2. 只用任务 `t` 的训练集做 `K` 步单任务 LoRA 预训练。
3. 在一个 calibration split 或训练集采样上计算平均 LoRA 梯度：

```text
r_t^A = mean_{(x,y) in C_t} grad_{A} L_t(x,y)
r_t^B = mean_{(x,y) in C_t} grad_{B} L_t(x,y)
```

这里的 `r_t^A/r_t^B` 是任务 `t` 的“有益更新方向”参考。关键约束是：所有临时单任务模型和最终多任务模型必须共享同一初始 LoRA 坐标，否则 LoRA 参数空间不对齐。

### Phase B: 多任务训练中的样本级冲突检测

每个多任务 step 中，每个任务取一个 batch。对样本 `i`，其来源任务为 `s`，计算该样本 LoRA 梯度 `g_i^A/g_i^B`。对每个被保护任务 `u != s`：

```text
conflict(i, u, group) = cos(g_i^group, r_u^group) < -tau
```

其中 `group` 为 `lora_A` 或 `lora_B`。

### Phase C: 投影裁剪

硬投影形式：

```text
g_i <- g_i - min(dot(g_i, normalize(r_u)), 0) * normalize(r_u)
```

为了避免把来源任务也削弱掉，应保留 source direction：

```text
dot(g_i_after, r_s) >= rho * max(dot(g_i_before, r_s), 0)
```

更稳妥的 soft 形式：

```text
g_i <- g_i - gamma * min(dot(g_i, normalize(r_u)), 0) * normalize(r_u)
```

当前诊断结果建议从 `tau=0.1, gamma=0.25` 起步，而不是直接 hard projection。

### Phase D: 梯度聚合

1. LoRA 参数使用投影后的单样本梯度均值。
2. 非 LoRA 参数和分类头使用多任务 batch 梯度均值。
3. 记录投影比例、冲突次数、各任务主指标、worst-task 指标。

## 2. Current Code Check

原始 `sampleguard` 并不是上述框架。它是在多任务训练过程中，用当前 task-batch 梯度的 EMA 在线更新 `task_refs`，然后用这些在线参考方向裁剪样本梯度。

关键位置：

- `experiments/m1/train_glue_lora.py`: `SampleGuardState.task_refs`
- `combine_sampleguard_grads(..., update_refs=True)`
- 训练分支中 `sampleguard` 使用 `update_refs=args.method == "sampleguard"`

本次新增了 `sampleguard_calibrated`：

- 单任务预训练标定：`build_calibrated_sampleguard_refs`
- 固定预标定参考方向：`reference_source = single_task_pretrain`
- 初始化对齐：`aligned_initialization = True`
- 多任务训练时冻结参考方向：`update_refs=False`

## 3. Diagnostic Experiments

结果目录：

```text
results/m1/calibrated_budget_20260624_091149
```

公共设置：

| Item | Value |
|---|---|
| Backbone | `roberta-base` |
| Tasks | MNLI / QQP / SST-2 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Batch | 32 per task |
| Train budget | 1000 multi-task steps |
| Eval | full GLUE validation split |
| Seed | 0 |
| Calibrated pretrain | 500 steps per task |
| Calibrated reference | 80 batches per task |
| Sample projection | 16 samples per task per step |

| Run | Avg | Worst | MNLI | QQP | SST-2 | Projection | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `JOINT_R8_1K` | 0.821279 | 0.770352 | 0.770352 | 0.777202 | 0.916284 | 0.000000 | joint LoRA |
| `ORTHO_R8_1K` | 0.816050 | 0.760163 | 0.760163 | 0.773997 | 0.913991 | 0.000000 | Ortho-LoRA |
| `SAMPLEGUARD_ONLINE_R8_1K` | **0.831724** | **0.782272** | **0.782272** | **0.787441** | **0.925459** | 0.739073 | existing online EMA refs |
| `SAMPLEGUARD_CALIBRATED_R8_1K` | 0.664767 | 0.542741 | 0.542741 | 0.682064 | 0.769495 | 0.768323 | first calibrated attempt, unaligned init |
| `SAMPLEGUARD_CALIBRATED_ALIGNED_HARD_R8_1K` | 0.669853 | 0.527662 | 0.527662 | 0.666531 | 0.815367 | 0.819625 | aligned init, hard projection |
| `SAMPLEGUARD_CALIBRATED_ALIGNED_SOFT_R8_1K` | 0.820119 | 0.766790 | 0.772695 | 0.766790 | 0.920872 | 0.207625 | aligned init, soft projection, `tau=0.1`, `gamma=0.25` |

## 4. Interpretation

1. 当前旧实验里的 `sampleguard` 不是用户提出的“单任务预训练标定方向”框架，而是在线 EMA 参考方向框架。
2. 新增的 `sampleguard_calibrated` 已按预训练标定思路实现，但直接 hard projection 明显过度裁剪，尤其伤害 MNLI。
3. 初始化对齐后 hard projection 仍崩，说明主要问题不只是坐标对齐，而是“固定单任务参考方向 + 硬裁剪”过于强硬。
4. soft projection 可以恢复到接近 Joint 的水平，但在 1K-step 预算下仍低于在线 SampleGuard。
5. 因此该方法可行性仍存在，但论文级方案不应采用朴素 hard projection；应把“单任务预训练方向”作为 prior，再用 soft/threshold/动态刷新控制裁剪强度。

## 5. Recommended Next Design

建议将方法改成 **Calibrated-Online SampleGuard**：

1. 用单任务预训练得到 `r_t^0`，作为任务参考方向 prior。
2. 多任务训练时维护在线方向 `r_t^online`，但用校准 prior 约束：

```text
r_t <- normalize(lambda * r_t^0 + (1 - lambda) * EMA(g_t^batch))
```

3. 使用 soft projection，默认 `tau in {0.05, 0.1, 0.2}`，`gamma in {0.1, 0.25, 0.5}`。
4. 先只在 `lora_B` 或 effective LoRA update `Delta W = B A` 上做投影，减少 LoRA A/B 参数化不唯一带来的噪声。
5. 论文实验应报告：
   - 与 Joint-LoRA、Ortho-LoRA、PCGrad、在线 SampleGuard 比较；
   - rank 4/8/16/32；
   - 至少 3 seeds；
   - projection ratio / conflict matrix / worst-task recovery；
   - full 21050-step GLUE M1 设置。

