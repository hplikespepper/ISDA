# ISDA 架构改进方案

> 核心思想：将 DeMo 的"Intent/State 双流解耦 + 耦合预测"适配到 ISDA 的 AR 分段框架，形成 **双流持久 + 段内耦合预测** 的架构。

---

## 一、Intent / State 双流解耦

### 1.1 维度设计

| 组件 | 原 ISDA | 改进后 | 说明 |
|------|---------|--------|------|
| `intent_tokens` | `(B, K, C)` | `(B, K, C)` | 不变，建模空间意图"去哪里" |
| `state_tokens` | `(B, K, C)` | `(B, L, C)`, L=10 | **核心变化**：从 mode 维改为时间维，建模时序动力学"怎么去" |
| `time_query` | `(B, 60, C)` 截段 | **移除** | 功能合并入 state 的时序位置编码 |
| `seg_embed` | `(S, C)` | **移除** | 与 time_query 语义重叠 |

两流职责正交：Intent 在 **K 维**（mode）分化，State 在 **L 维**（时间步）分化。

### 1.2 初始化

**Intent**：focal agent token 经 MLP → `(B, C)` + 可学习 mode embedding `(K, C)` → `(B, K, C)`

**State**：采用 concat(carry, time_scalar) → MLP 逐步时序展开：

```python
# 预计算全局 60 步标量时间值，每段按 L=10 截取
time_scalars = [0.1, 0.2, ..., 6.0]  # 共 60 步

# 首段 carry：focal agent token → MLP → (B, C)
# 后续段 carry：上一段 state 经 Mamba 后的末尾状态 state_processed[:, -1, :] → (B, C)
for t in range(L):
    time_val = time_scalars[seg_idx * L + t]            # 绝对时间值
    state_tokens[:, t] = temporal_expand_mlp(
        torch.cat([carry, time_val.expand(B, 1)], dim=-1)  # (B, C+1)
    )                                                    # → (B, C)
# state_tokens: (B, L, C)，每步内容本质不同
```

- carry 和标量时间在**不同通道**拼接，MLP 可学到时间条件化的非线性变换
- State 初始化**不依赖** intent（解除原 `state += intent` 耦合）
- 首段和后续段使用**同一个** `temporal_expand_mlp`，仅 carry 来源不同

**候补方案 A**：MLP(carry + tpe)，即 carry 与预计算的 C 维时序位置编码广播相加后过 MLP。区分能力弱于主方案。

**候补方案 B**：简单广播 `carry.unsqueeze(1) + tpe`。最简但表达力最弱。

方案优先级：**主方案 > 候补 A > 候补 B**。如遇训练不稳定可降级。

### 1.3 独立处理

每段耦合前，两流各自独立处理：

**Intent 流** `(B, K, C)`：
1. Map cross-attn：intent 作为 Q，地图编码作为 K/V — 车道结构指导空间意图
2. Social cross-attn：intent 作为 Q，社交编码作为 K/V — 周围 agent 行为影响意图分化
3. Mode self-attn：K 个 mode 之间互相感知，维护多样性
4. 辅助输出：独立解码 K 条 coarse 轨迹（辅助监督用）
5. 输出即为新的 `intent_tokens`（**直接更新**，无门控）

**State 流** `(B, L, C)`：
1. Map cross-attn：state 作为 Q，地图编码作为 K/V — 车道结构约束时序规划
2. Social cross-attn：state 作为 Q，社交编码作为 K/V — 周围 agent 行为影响时序规划
3. 段内 Mamba（双向）：在 L=10 步上建模段内时序依赖
4. 辅助输出：独立解码 1 条 dense 轨迹（辅助监督用）

> 两流在独立处理阶段**无任何交互**，但各自均与完整的场景上下文（map + social）进行注意力交互，与 DeMo 中两种查询都和场景编码交互的设计一致。如实验发现 intent 缺乏反馈，可考虑增加可选的 motion cross-attn（intent Q × proposer motion_last KV）作为门控残差更新。

### 1.4 耦合机制

两项广播加法（借鉴 DeMo）：

```python
coupled_query = (
    intent_tokens.unsqueeze(2)     # (B, K, 1, C)  空间意图
    + state_tokens.unsqueeze(1)    # (B, 1, L, C)  时序动力学（已含时间位置）
)                                  # → (B, K, L, C)
```

耦合后送入 Proposer：map/social cross-attn → Mamba → mode self-attn → output heads → `seg_pos, seg_scale, ...`

Refiner（可选）：对 proposer 输出残差精修。

### 1.5 State 段间传递

```python
# Mamba 末尾状态作为下一段 carry
state_carry = state_processed[:, -1, :]    # (B, C)
# 用 §1.2 同一个 temporal_expand_mlp 展开为下一段的 state_tokens
```

State 不从 proposer motion 输出反馈，完全依赖 Mamba 末尾状态的 SSM 聚合特性。

### 1.6 独立监督

| 监督层 | 来源 | 损失 |
|--------|------|------|
| **State 辅助** | state `(B,L,C)` → MLP → dense 轨迹 `(B,60,2)`（6段拼接） | SmoothL1 vs focal GT（无 mode 选择） |
| **Intent 辅助** | intent `(B,K,C)` → MLP → 每段 `(B,K,L,2)` → 拼接 `(B,K,60,2)` + `(B,K)` probs | best-of-K SmoothL1 + CE |
| **主监督** | 耦合后 proposer/refiner 输出 | reg + cls + Laplace（与原 ISDA 一致） |

三层监督确保：intent 学到方向分化，state 学到时序动力学，耦合产物综合两者产出高质量预测。

### 1.7 物理量提取

从耦合后的 fused feature `(B,K,L,C)` 在每段末尾提取物理量，与原 `PhysicsState` 接口一致。

---

## 二、上下文更新策略

### 2.1 Social 更新：特征复用 + 动态位置注入

**核心逻辑**：周围 agent 的"身份特征"在预测窗口内不变，变的只是"空间位置"。

**不变项**：Encoder 输出的 actor feature $H_{id}$ `(B, N, C)`，全程复用。

**变动项**：Focal 和 others 的位置每段更新：
- Focal：取本段 proposer 输出的末端位置
- Others：通过 `others_segment_head` 逐段预测

每段构造新的 social token：

$$H_{social}^{(s)} = H_{id} + PE(\text{others\_pos}_s - \text{focal\_pos}_s)$$

#### Others 逐段预测

```python
others_input = H_id + PE(others_current_pos)       # (B, N-1, C)
delta = others_segment_head(others_input)           # → (B, N-1, L, 2)
others_seg_traj = others_current_pos.unsqueeze(2) + cumsum(delta, dim=2)
others_current_pos = others_seg_traj[:, :, -1].detach()  # 段末位置传入下段
```

- 与 focal 的 AR 结构一致：逐段预测，l_others 逐段监督
- 输入融合身份特征 + 动态位置，无需维护独立的 `others_rollout_state`

**候补方案**：如模型同时做 joint prediction，可直接使用 decoder 级别的各 agent 预测位置。

### 2.2 Map 更新：仅更新 Query 侧位置编码

地图是**静态**的，不需要像 social 那样逐段重建 token。

ISDA 使用 Transformer 编码地图，所有 token 全连接。Attention 通过 Q-K dot-product 自动给近处高权重、远处低权重。因此只需更新 query 侧的位置编码：

```python
# Map K/V 编码在 AR 推进中不变
H_map = encoder_output_map   # (B, N_lane, C)

# 每段 s：仅更新 query 侧位置编码
# intent cross-attn: Q = intent + PE(focal_pos_s),  K/V = H_map
# state cross-attn:  Q = state  + PE(focal_pos_s),  K/V = H_map
```

| | Map | Social |
|---|-----|--------|
| 场景元素是否移动 | 否（静态） | 是（逐段移动） |
| 需更新的内容 | 仅 query 侧位置编码 | token 整体重建 |
| K/V | encoder 输出不变 | 每段用新 social token |

### 2.3 更新粒度

均在**段级别**进行（每段更新一次）。段长仅 1 秒，粒度与 intent/state 更新一致。

---

## 三、Loss 设计

### 3.1 完全兼容（无需修改）

`l_reg`, `l_cls`, `l_laplace`, `l_head`, `l_cont`, `l_reg_prop`, `l_head_prop`, `l_laplace_prop` — 耦合后 proposer 的输出维度与原 ISDA 一致。

### 3.2 需要适配

| 损失 | 适配方案 |
|------|----------|
| **l_phys** | 从耦合后 fused feature `(B,K,L,C)` 在段末提取 vel/accel → `(B,K,2)`，或从 state 通过 broadcasting 扩展到 K 维后过 MLP。接口与原 `PhysicsState` 一致，loss 代码无需改。 |

### 3.3 保留且简化

| 损失 | 变化 |
|------|------|
| **l_others** | 预测来源从 decoder 内 rollout_state 改为 `others_segment_head(H_id + PE(pos))`。逐段预测 + 逐段监督，6 段拼接为 `(B, N-1, 60, 2)`。`_others_loss()` 代码无需修改。 |

### 3.4 新增损失

| 损失 | 说明 |
|------|------|
| **l_dense** | State 流独立输出，6 段 concat → `(B, 60, 2)` vs focal GT，SmoothL1 |
| **l_intent_aux** | Intent 流独立输出，6 段 concat → `(B, K, 60, 2)` + `(B, K)` probs，best-of-K SmoothL1 + CE |

### 3.5 总 loss

```python
loss = (
    l_reg + l_reg_prop
    + lambda_heading * (l_head + l_head_prop)
    + l_cls + l_laplace + l_laplace_prop
    + lambda_phys * l_phys
    + lambda_cont * l_cont
    + lambda_dense * l_dense                  # 🆕 state 流独立监督
    + lambda_intent * l_intent_aux            # 🆕 intent 流独立监督
    + lambda_others * l_others                # 逐段预测
)
```

建议：`lambda_dense = 1.0`，`lambda_intent = 0.5`。新 loss 前 5 epoch 线性 warmup。

---

## 四、架构流程

```
对于每段 seg_idx = 0, 1, ..., 5：

┌─────────── 独立流处理 ───────────┐
│                                   │
│  Intent 流 (B, K, C)：            │
│    map cross-attn                 │
│    + social cross-attn            │
│    + mode self-attn               │
│    → 输出 K 条 coarse 轨迹        │
│      (辅助监督: best-of-K L1+CE) │
│    → 输出即为新 intent_tokens     │
│                                   │
│  State 流 (B, L, C)：             │
│    map cross-attn                 │
│    + social cross-attn + 段内 Mamba│
│    → 输出 1 条 dense 轨迹         │
│      (辅助监督: SmoothL1)        │
│                                   │
└─────────── 耦合预测 ────────────┘
│                                   │
│  耦合：                            │
│    intent[:,:,None] +             │
│    state[:,None,:]                │
│    → (B, K, L, C)                 │
│                                   │
│  Proposer：                       │
│    map/social cross-attn → Mamba  │
│    → mode self-attn → heads       │
│    → seg_pos, seg_scale, ...      │
│    (主监督: reg+cls+Laplace)      │
│                                   │
│  Refiner（可选）：残差精修         │
│                                   │
└─────────── 段间更新 ────────────┘
│                                   │
│  State 传递：                      │
│    carry = state_processed[:,-1]  │
│    → concat(carry, time) → MLP    │
│    → 新 state_tokens (B, L, C)    │
│                                   │
│  Intent 已在独立处理中直接更新     │
│                                   │
│  Others 逐段预测：                 │
│    H_id + PE(pos) → segment_head  │
│    → cumsum → 段末位置             │
│    (l_others 监督)                │
│                                   │
│  Social 更新：                     │
│    focal_pos ← proposer 末端      │
│    H_social = H_id + PE(rel_pos)  │
│                                   │
│  Map 更新：                        │
│    query 侧 PE(focal_pos) 更新    │
│    K/V 不变                        │
│                                   │
│  → 传入下一段                     │
└───────────────────────────────────┘
```

---

## 五、与 DeMo 的关键区别

| 方面 | DeMo（单次） | 本方案（AR 分段） |
|------|-------------|-------------------|
| 执行次数 | 阶段一 + 阶段二各 1 次 | 每段重复：独立处理 → 耦合 → 预测 → 更新 |
| 双流生命周期 | 耦合后即废弃 | **跨段持续存在**，每段独立更新后传入下一段 |
| State 时间跨度 | 一次建模 60 步 | 每段 L=10 步，跨段通过 Mamba 末尾状态延续 |
| 段间信息传递 | 无 | State: Mamba carry；Intent: 直接更新 |
| 独立监督 | dense_pred + y_hat | 同样（l_dense + l_intent_aux） |

---

## 六、潜在风险

| 风险 | 缓解 |
|------|------|
| AR 误差累积 | State 段间传递取 Mamba 末尾摘要（自然平滑）；Intent 每段基于新 map 上下文自动校正 |
| State 共享 K 维丢失 mode 差异 | State 建模物理通用时序基底（对所有意图通用），分化完全由 intent 在 K 维驱动 |
| 长时 social 语义漂移 | 位置注入通过 cross-attn 隐式捕获变化；必要时后半段加轻量 social feature 微调 |
