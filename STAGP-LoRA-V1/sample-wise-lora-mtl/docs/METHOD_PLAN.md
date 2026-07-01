# SampleGuard-LoRA 方法设计

## 1. Problem Setup

给定 `K` 个任务的数据集 `D_1, ..., D_K`，使用冻结的 LLM backbone `f_{\theta_0}`，只训练 LoRA 参数：

```text
W_l = W_l^0 + alpha / r * B_l A_l
```

其中 `A_l in R^{r x d}`，`B_l in R^{m x r}`。训练目标是最小化多任务 loss：

```text
L(theta) = sum_t lambda_t E_{(x,y) in D_t} L_t(f_theta(x), y)
```

难点在于：来自任务 `s` 的某个样本 `i` 的 LoRA 梯度 `g_i` 可能与任务 `u` 的 reference gradient 方向相反，导致任务 `u` 性能下降。

## 2. Sample-Level Conflict Attribution

对样本 `i`，只考虑 LoRA 参数 `theta_L = {A_l, B_l}` 的 per-sample gradient：

```text
g_i = grad_{theta_L} L_i
```

对每个任务 `t` 维护一个 reference gradient：

```text
m_t <- beta m_t + (1 - beta) mean_{j in B_t} g_j
q_t = m_t / (||m_t|| + eps)
```

样本 `i` 对任务 `t` 的冲突分数：

```text
c(i, t) = cos(g_i, m_t) = <g_i, m_t> / (||g_i|| ||m_t|| + eps)
```

若 `c(i, t) < -tau`，认为该样本对任务 `t` 有负迁移风险。

## 3. Guarded Projection

假设样本 `i` 来自源任务 `s`，需要保护的冲突任务集合为：

```text
C_i = {u != s | <g_i, q_u> < -tau}
```

目标是找到修正后的样本梯度 `h_i`：

```text
min_h ||h - g_i||_2^2
s.t. <h, q_u> >= -epsilon_u,  for all u in C_i
     <h, q_s> >= rho * max(<g_i, q_s>, 0)
```

解释：

- 第一组约束避免继续伤害被保护任务。
- 第二组约束保留源任务正向更新，避免把样本自己的学习信号也抹掉。
- 当只有一个冲突任务时，有闭式投影；多个冲突任务时可在 `|C_i|` 维小 Gram 矩阵上解 QP。

一个软投影版本：

```text
h_i = g_i - gamma_i * sum_{u in C_i} min(<g_i, q_u>, 0) q_u
```

其中 `gamma_i in [0,1]` 根据冲突强度、训练步数或验证集信号调节。

## 4. LoRA Projection Space

### Mode A: Parameter-Space Projection

直接拼接所有 LoRA 参数梯度：

```text
g_i = concat(vec(grad A_l), vec(grad B_l)) over selected layers
```

优点：实现简单，适合第一版。  
缺点：受 LoRA `B S, S^{-1} A` 重参数化影响。

### Mode B: Induced-Update Projection

对每层使用一阶 induced weight update：

```text
delta W_l(i) ~= B_l delta A_l(i) + delta B_l(i) A_l
```

用 `delta W` 的 Frobenius inner product 计算冲突。  
优点：更接近真实权重变化。  
缺点：计算更重，需要低秩内积或随机投影近似。

建议论文主方法先用 Mode A，重要消融加入 Mode B。

## 5. Training Algorithm

每一步：

1. 从多个任务采样 mixed mini-batch。
2. 对 LoRA 参数计算每个样本的 gradient `g_i`。
3. 更新每个任务的 EMA reference gradient `m_t`。
4. 对每个样本计算 `c(i, t)`。
5. 对冲突样本执行 guarded projection 得到 `h_i`。
6. 聚合 `g = mean_i h_i`，更新 LoRA 参数。
7. 记录 conflict matrix、projection ratio、projection norm。

## 6. Implementation Notes

- 第一版可用 microbatch size 1 + gradient accumulation 获取 per-sample LoRA gradient，慢但可靠。
- 后续可用 `torch.func.vmap` 或 Opacus per-sample gradient 机制优化。
- 对 LLaMA2-7B 建议 QLoRA 4-bit，LoRA rank `r in {8,16,32}`，只在 attention projection 或 attention+MLP projection 上训练。
- 参考梯度 `m_t` 不应每步完全替换，建议 `beta=0.9/0.99`。
- 阈值 `tau` 建议从 `{0, 0.05, 0.1}` 搜索。
- 投影强度 `gamma` 建议从 `{0.25, 0.5, 1.0}` 搜索。

## 7. Expected Advantages

- 比 vanilla multi-task LoRA 更少负迁移。
- 比 PCGrad/Ortho-LoRA 更细粒度，因为不是整个任务梯度都被投影。
- 可以解释哪些样本或任务组导致冲突。
- 对任务分布不均衡更鲁棒，因为冲突检测发生在样本层面。

## 8. Main Failure Modes

- 单样本梯度过噪，导致误投影。
- 投影过强，削弱正迁移。
- 任务 reference gradient 受 batch 采样影响大。
- 对生成任务的 metric 波动大，需要多 seed 和 task-normalized score。
- 计算开销过大，需要报告 wall-clock overhead。

