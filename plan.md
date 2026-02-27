# ISDA 架构更新方案（修订版）

## 更新日期：2025-02-25

本文档记录对 ISDA 解码器架构的核心修改方案。核心思想是将 DeMo 的"两阶段单次"解耦设计适配到 ISDA 的自回归（AR）分段框架中，形成"双流持久 + 段内耦合预测"的架构。

---

## 〇、DeMo 原始架构回顾

理解改进方案前，需先准确理解 DeMo 的两阶段流程：

**阶段一：两个查询独立处理**
- **State 查询** `(B, 60, C)`：从标量时间值经 MLP 初始化（每个未来时间步一个 token），经 scene cross-attn + 双向 Mamba 建模时序一致性。**State 查询本身可以独立解码出一条稠密轨迹**（dense_pred，受 L1 监督）。
- **Mode 查询** `(B, K, C)`：从可学习 Embedding + ego agent 特征初始化（每个 mode 一个 token），经 scene cross-attn + mode self-attn 建模方向意图。**Mode 查询本身可以独立解码出 K 条初始轨迹**（y_hat，受 L1 + CE 监督）。
- 两个查询在阶段一中**完全独立**，各自有独立的输出头和监督信号。

**阶段二：耦合精修**
- **耦合方式**：广播加法 `mode[:, :, None] + state[:, None, :]` → `(B, K, 60, C)`
- **精修流程**：耦合后的混合查询经过 scene cross-attn → self-attn → cross-mode self-attn → 双向 Mamba → 最终输出头
- **输出**：质量更高的精修轨迹 y_hat_new

**关键特征**：DeMo 是**单次前向**（non-AR），阶段一和阶段二各执行一次。耦合后原始的 mode 和 state 查询**不再更新**。

---

## 一、Intent/State 双流解耦重构

### 1.1 问题诊断

当前 ISDA 的 `intent_tokens` 和 `state_token` 存在表征纠缠：

- 两者均从上下文编码初始化，维度相同 `(B, K, C)`
- 两者都在 **mode 维度 K** 上广播
- 段查询构造为四项直接相加：`time_query + seg_embed + proj(state) + proj(intent)`
- 经过共享线性层后，网络难以区分"去哪里"和"怎么去"
- State 的初始化依赖 intent（`state = state_base + intent_tokens`），进一步加剧耦合
- State 的段间更新仅用 motion 最后一步的 hidden（`motion_last`），丢失了时序结构

### 1.2 改进目标：双流持久 + 段内耦合

将 DeMo 的两阶段设计适配到 AR 框架：

- **Intent 流**（空间意图）："去哪里" — 在 **mode 维度 K** 广播，跨段持续存在并直接更新（独立处理后输出即为新 intent）
- **State 流**（时序动力学）：“怎么去” — 在 **时间维度 L** 广播，跨段持续存在并从 Mamba 末尾状态传递更新
- **耦合**：仅在每段需要预测时才进行，耦合产物用于 proposer 解码轨迹
- **Refiner**：可选地对 proposer 输出进行残差精修
- **双流不消失**：传给下一段的依旧是更新后的独立 intent 和 state，而非耦合产物

### 1.3 与 DeMo 的关键区别

| 方面 | DeMo（单次） | ISDA（AR 分段） |
|------|-------------|-----------------|
| 执行次数 | 阶段一 + 阶段二各 1 次 | 每段重复：独立处理 → 耦合 → 预测 → 更新 |
| 双流生命周期 | 耦合后即废弃 | **跨段持续存在**，每段独立更新后传给下一段 |
| State 时间跨度 | 一次建模全部 60 步 | 每段建模 L=10 步，跨段通过状态传递延续 |
| 段间信息传递 | 无（非 AR） | State 从 Mamba 末尾状态传递；Intent 直接更新 |
| 独立监督 | ✓ dense_pred + y_hat | ✓ 同样需要（见 §1.8） |

### 1.4 维度设计

| 组件 | 当前 ISDA | 改进后 | 说明 |
|------|----------|--------|------|
| `intent_tokens` | `(B, K, C)` | `(B, K, C)` | **不变**，仍建模空间意图 |
| `state_tokens` | `(B, K, C)` | `(B, L, C)`，L=10 | **核心变化**：从 mode 维改为时间维，内含绝对时序位置 |
| `time_query` | `(B, 60, C)` 截取段 | **移除**（合并入 state 的 temporal_pos_embed） | 见 §Q4/Q7 |
| `seg_embed` | `(S, C)` | **移除**（与 time_query 语义重叠） | 见 §Q4 |

两组件职责对比（time_query 和 seg_embed 已合并入 state 的 temporal_pos_embed，见 §Q4/Q7）：

| 组件 | 维度 | 职责 | 段间行为 |
|------|------|------|----------|
| `state_tokens` | `(B, L, C)` | 时序动力学 + 绝对时间定位（"怎么去 + 第几步"） | 每段从 Mamba 末尾状态 + 新段时序位置编码重建 |
| `intent_tokens` | `(B, K, C)` | 空间意图（"要去哪个方向"） | 跨段直接更新（独立处理后输出即为新值） |

原 `time_query`（绝对时序位置）的信息已合并到 state 初始化的 `temporal_pos_embed` 中。`seg_embed` 与 time_query 语义重叠，一并移除。

### 1.5 每段 AR 循环的完整流程

（以 §五 的修正版为准，此处为简要概览）

见 [§五、修正后的架构流程](#五修正后的架构流程) 的完整流程图。

### 1.6 初始化

**Intent 初始化**（与当前基本一致）：
- 从 focal agent token 经 MLP → `(B, C)` + 可学习 mode embedding `(K, C)` → `(B, K, C)`

**State 初始化**：
- 预计算全局 60 步的标量时间值 `time_scalars`（0.1, 0.2, ..., 6.0），每段按 L=10 截取
- 采用 **concat(carry, time_scalar) → MLP** 做时序展开（DeMo 风格，见 §Q5）
- 首段：focal agent token 经 MLP → `(B, C)` 作为初始 carry
- 后续段：取上一段 state 经 Mamba 处理后的末尾时刻 `(B, C)` 作为 carry
- 时序展开：`state_next[t] = temporal_expand_mlp(concat(carry, time_scalars[seg*L+t]))`  →  `(B, L, C)`
  - carry `(B, C)` 和标量时间值 `(1,)` 拼接后送入 MLP，MLP 可以根据不同时间值对 carry 做不同的非线性变换
  - 每步内容本质上不同（而非简单加法偏移），类似 DeMo 原版从独立标量时间生成 state 的方式
- State 初始化**不依赖** intent（解除当前 ISDA 的 state += intent 耦合）
- 承载了原 time_query 和 seg_embed 的全部信息

### 1.7 耦合机制

每段预测时的耦合方式（借鉴 DeMo 的广播加法，精简为两项）：

```
coupled_query = (
    intent_tokens.unsqueeze(2)     # (B, K, 1, C)  空间意图（K维有结构）
    + state_tokens.unsqueeze(1)    # (B, 1, L, C)  时序动力学（L维有结构，已含时间位置）
)                                  # → (B, K, L, C)
```

Intent 在 K 维有变化（不同 mode 不同方向），State 在 L 维有变化（不同时间步不同动力学 + 绝对时间定位），两者在正交维度上发挥作用。

无需额外的 time_query 或 seg_embed——时间位置信息已由 state 的 `temporal_pos_embed` 携带。

### 1.8 独立监督（关键）

为了防止任一流退化为平凡表征，**两个流各自需要独立的辅助监督信号**（与 DeMo 一致）：

- **Intent 流辅助监督**：intent_tokens 经独立输出头 → K 条 coarse 轨迹（类似 DeMo 的 y_hat），受 best-of-K L1 + CE 监督
- **State 流辅助监督**：state_tokens 经独立输出头 → 1 条 dense 轨迹（类似 DeMo 的 dense_pred），受 L1 监督
- **主监督**：耦合后 proposer/refiner 输出受完整的 reg + cls + Laplace 监督

这三层监督确保：intent 学到有意义的方向分化，state 学到有意义的时序动力学，耦合产物综合两者产出高质量预测。

### 1.9 State 流的独立处理

每段中，state_tokens `(B, L, C)` 在耦合前的独立处理：

1. **Social cross-attn**：state_tokens 作为 query，社交编码作为 key/value — 因为周围 agent 的动态行为直接影响"怎么去"的时序规划
2. **段内 Mamba**（双向）：在 L=10 步上建模段内时序依赖；跨段的长程动力学通过 Mamba 末尾状态传递延续
3. **可选辅助输出**：独立解码出 dense 轨迹用于辅助监督

### 1.10 Intent 流的独立处理

每段中，intent_tokens `(B, K, C)` 在耦合前的独立处理：

1. **Map cross-attn**：intent_tokens 作为 query，地图编码作为 key/value — 因为车道结构直接影响"去哪里"的空间规划
2. **Mode self-attn**：K 个 mode 之间的自注意力，维护多样性
3. **可选辅助输出**：独立解码出 K 条 coarse 轨迹用于辅助监督

### 1.11 State 的跨 mode 处理与段间传递

关键决策：**state 保持共享 `(B, L, C)`，不分 mode**。

**段间传递（见 §Q5）**：
- 取 state 经 Mamba 处理后的最后时刻 `state_processed[:, -1, :]` → `(B, C)` 作为 carry
- 该向量已由 Mamba 聚合了整段的时序信息（SSM 天然特性）
- 采用 **concat(carry, time_scalar) → MLP** 做时序展开 → `(B, L, C)`
  - 每个时间步的标量时间值不同，MLP 可学到对 carry 做时间条件化的非线性变换
  - 与首段初始化使用**同一个** `temporal_expand_mlp`，仅 carry 来源不同
- 无需从 proposer motion 输出反馈（信息流更干净）

设计逻辑：
- **State**：建模全局时序动力学（K 个 mode 共享的运动基底——物理规律对所有意图通用）
- **Intent**：负责 mode 分化（不同目的地/路径）
- 分化完全由 intent 在 K 维驱动，state 在 L 维提供时序基底

### 1.12 物理量提取

State 模块附带 velocity/acceleration 提取头，**仅用于 $L_{phys}$ 辅助损失**，不参与主通道状态传递。引导 state tokens 学习有物理意义的时序表征。

---

## 二、Social 编码更新策略

### 2.1 问题诊断

当前 ISDA 的 social 更新策略复杂且存在问题：
- 通过 MLP 预测其他 agent 的 10 步位移再做门控残差更新，耦合了“others 轨迹预测”与“social token 更新”两个职责
- 未清晰分离“身份信息”（不变）和“位置信息”（随预测演化）

### 2.2 改进方案：特征复用 + 动态位置注入（Feature Reuse + Dynamic Positional Injection）

**核心逻辑**：周围 Agent 的"身份特征"是不变的，变的只是"我在哪"。

#### 不变项（Static Identity）

Encoder 输出的 actor feature $H_{id}$，包含历史轨迹压缩后的高维语义（如"激进的驾驶员"、"正在左转趋势"等行为模式）。这些语义在 6 秒预测窗口内不会突变。

$H_{id}$ 在自回归循环开始前计算一次，之后全程复用。

#### 变动项（Dynamic Position）

Focal 和 others 在每段 AR 循环中都会发生位移：
- **Focal**：从当段 proposer 输出的末端位置
- **Others**：通过轻量 `others_segment_head` **逐段预测** L=10 步位移，取段末位置作为下一段的起点

两者均随 AR 段推进而更新，用于计算新的相对位置编码。

#### Others 逐段预测机制

每段用轻量 MLP 对 others 预测下一段位移，输入融合身份特征与当前位置：

```
others_input = H_id + PE(others_current_pos)       # (B, N-1, C)
delta = others_segment_head(others_input)           # (B, N-1, L*2) → reshape → (B, N-1, L, 2)
others_seg_traj = others_current_pos.unsqueeze(2) + cumsum(delta, dim=2)  # (B, N-1, L, 2)
others_current_pos = others_seg_traj[:, :, -1].detach()  # 更新为段末位置
```

设计与 social token 更新的“特征复用 + 动态位置注入”哲学一致：$H_{id}$ 提供行为语义，$PE(\text{pos})$ 提供当前空间位置，每段的位置编码不同使 MLP 能根据当前空间上下文产生不同的位移预测。

优势：
- **与 AR 结构一致**：others 也逐段预测，l_others 逐段监督，6 段拼接得到完整 60 步轨迹
- **递进式位置更新**：每段 others 的新位置基于上一段的预测结果，而非一次性固定
- **计算轻量**：每段仅一次 MLP 前向，输入维度与 social token 相同

#### 更新策略

在第 $s$ 段，构造新的 social token：

$$H_{social}^{(s)} = H_{id} + PE(\Delta P_s)$$

其中：
- $H_{id}$：`(B, N_agents, C)` — Encoder 输出，**固定复用**
- $\Delta P_s$：`(B, N_agents, 2)` — 第 $s$ 段初始时刻 others 与 focal 之间的相对位置
- $PE(\cdot)$：位置编码函数（MLP），将 2D 相对偏移映射为 C 维向量

具体计算：
$$\Delta P_s = \text{others\_pos}_s - \text{focal\_pos}_s$$

- $\text{focal\_pos}_s$：第 $s-1$ 段 proposer 输出的 focal 末端位置（首段用历史末端位置）
- $\text{others\_pos}_s$：第 $s-1$ 段 `others_segment_head` 预测的 others 末端位置（首段用历史末端位置）

### 2.3 合理性分析

| 角度 | 分析 |
|------|------|
| **信息论** | Encoder 已将历史轨迹压缩为高维语义 $H_{id}$，预测窗口内这些语义不会突变，重新提取是冗余计算 |
| **与整体架构一致** | 这也是对 social encoding 的"语义-空间解耦"——$H_{id}$ 是"who"（身份），$PE(P_s)$ 是"where"（位置），与 focal agent 的 intent/state 解耦哲学完全一致 |
| **计算效率** | 避免每段重新过预测头或 re-encode，仅需一次 MLP 前向 |
| **注意力自适应** | cross-attention 会根据 query（focal）与 key（social）之间的相对位置变化自适应调整注意力权重，已隐式捕获了行为变化 |

### 2.4 位置来源（方案 A）

**Focal 和 others 都在移动**，相对位置同时取决于两者的更新位置：

- **Focal 位置**：第 $s-1$ 段 proposer 预测的 focal 末端位置 `focal_end_pos`（首段用历史末端 `x_positions[:, 0, -1]`）
- **Others 位置**：第 $s-1$ 段 `others_segment_head` 预测的 others 末端位置（首段用历史末端 `x_positions[:, 1:, -1]`）
- **相对位置**：`rel_pos_s = others_pos_s - focal_pos_s` → `PE(rel_pos_s)` 注入 social token

语义：**随着 AR 推进，focal 和 others 都在逐段移动，相对位置反映的是“此时此刻 focal 和周围 agent 的真实空间关系”**。

备用方案 B：如果模型同时做 joint prediction，可直接使用 decoder 级别的各 agent 预测位置。

### 2.5 更新粒度

Social 更新在 **段级别** 进行（每段更新一次），而非每个时间步。理由：
- 段长仅 1 秒（10 步），agent 位置变化有限
- 段级更新与 intent refine 和 state update 的粒度一致
- 减少计算开销

### 2.6 Map 上下文更新

**与 Social 更新的本质区别**：地图是**静态**的——车道中心线、交叉口不会移动，只有 focal agent 在移动。因此 map 不需要像 social 那样逐段重建 token，只需**更新 query 侧的位置编码**。

ISDA 使用 DeMo 同款 Transformer 编码地图：所有 token（lane、agent）在 attention mask 允许范围内全连接。Attention 机制通过 query（focal 当前位置）与 key（地图元素位置）的 dot-product 自动给近处元素高权重、远处元素低权重。因此：

**更新策略**：每段仅更新 focal query 中的位置编码（`PE(focal_pos_s)`），map key/value 编码保持不变。

```
# Map 编码（encoder 输出）在 AR 推进中不变
H_map = encoder_output_map   # (B, N_lane, C)，静态

# 每段 s：仅更新 query 侧的位置编码
# intent cross-attn: Q = intent + PE(focal_pos_s),  K/V = H_map
# state cross-attn:  Q = state  + PE(focal_pos_s),  K/V = H_map
# → Attention 自动"把目光转向"focal 当前位置附近的地图元素
```

**与 social 更新的对比**：

| | Map | Social |
|---|-----|--------|
| **场景元素是否移动** | 否（车道静态） | 是（agent 逐段移动） |
| **需要更新的内容** | 仅 query 侧位置编码 | token 整体重建 `H_id + PE(rel_pos_s)` |
| **Key/Value** | encoder 输出不变 | 每段用新 social token |
| **哲学** | query 视角变化 → attention 自动重分配 | 特征复用 + 动态位置注入 |

---

## 三、合理性总体分析

### 3.1 设计优势

1. **语义清晰的解耦**：Intent 负责空间分化（K 维），State 负责时序动力学（L 维），职责正交
2. **DeMo 验证过的耦合机制**：广播加法在 DeMo 中已证明有效，迁移到 AR 设置自然
3. **双流持久保持信息**：不像 DeMo 耦合后即废弃，AR 设置中双流跨段累积信息，每段都能利用不断精化的 intent 和不断更新的 state
4. **独立监督防退化**：三层监督（intent 辅助 + state 辅助 + 耦合主监督）确保每个流都学到有意义的表征
5. **与 social 更新策略的一致性**：整体架构遵循"语义不变 + 空间动态注入"的统一哲学

### 3.2 潜在风险与缓解

| 风险 | 分析 | 缓解 |
|------|------|------|
| **~~State 流与 time_query 冗余~~** | ~~两者都在 L 维有变化~~ | **已解决**：time_query 的绝对时序位置信息已合并入 state 的 temporal_pos_embed，不再是独立组件（见 §Q7） |
| **AR 误差累积** | 每段的耦合误差可能逐段放大 | State 段间传递取 Mamba 末尾摘要（自然平滑）；Intent 每段独立处理会自动基于新的 map 上下文校正 |
| **State 共享而非分 mode** | State 是 `(B,L,C)` 共享所有 mode，可能丢失 mode-specific 的动力学差异 | State 的职责是建模物理通用的时序基底（加速/减速模式、转弯动力学），这些在不同 mode 间应当是共享的；分化完全由 intent 在 K 维驱动 |
| **独立流处理增加计算** | 两个流各自有 cross-attn + self-attn | 每个流的处理层数可以比当前 ISDA 的单流更少（如各 1-2 层），总计算量可控 |
| **长时预测 social 语义漂移** | 6 秒后 agent 行为语义可能已变 | 位置注入通过 cross-attn 的相对位置敏感性隐式捕获变化；必要时可在后半段加入轻量 social feature 微调 |

### 3.3 总体结论

该设计**合理且具有充分的理论和实践依据**。它本质上是将 DeMo 的"两阶段单次"解耦范式推广到 AR 分段设置，同时保留了 DeMo 的核心优势（独立流 + 耦合预测 + 独立监督），并通过 AR 的段间信息传递获得了额外的长程建模能力。

---

## 四、关键设计决策 Q&A

### Q1：DeMo 中 State 如何独立解码稠密轨迹？监督损失如何计算？

**State 的独立输出头**：DeMo 的 state 查询 `(B, 60, C)` 经过独立处理后，通过一个专用 MLP（`dense_predict`：`Linear(128→256) → GELU → LayerNorm → Linear(256→128) → GELU → Linear(128→64) → GELU → Linear(64→2)`）解码出 **1 条稠密轨迹** `(B, 60, 2)`——不分 mode，就是一条"平均最优"轨迹。

**损失计算**：直接对 GT 轨迹计算 Smooth L1 loss，**无 mode 选择**：
$$L_{dense} = \text{SmoothL1}(\text{dense\_pred},\ y_{gt})$$

这是一个简单的回归损失，不涉及 best-of-K 选择，因为 state 流只产生 1 条轨迹。

**在 AR-ISDA 中的适配**：每段 state `(B, L, C)` 经独立输出头 → `(B, L, 2)` 段内稠密轨迹，受段级 SmoothL1 监督。6 段拼接后等价于 DeMo 的 60 步 dense_pred。

### Q2：Intent 是否需要慢更新（gated update）？

**结论：不需要门控慢更新，Intent 应采用直接更新。**

分析：
- 在 DeMo 中，Intent/Mode 查询是**获得轨迹的基础**——Mode 查询独立就能产出 K 条完整轨迹（y_hat），是轨迹预测的主通道
- State 的角色更接近**时序精修**——它提供时序一致性的细节，耦合后产生质量更高的 y_hat_new
- 因此 **Intent 是"主干"，State 是"增强"**，而非反过来
- Intent 作为轨迹生成的基础，在 AR 设置中需要**积极响应新信息**（如新段的地图上下文），门控慢更新可能反而限制了 intent 的适应速度
- 门控更新更适合"怕破坏已有信息"的场景——但 intent 在每段的独立处理（map cross-attn + mode self-attn）本身就是在吸收新信息，直接输出即可

**修正**：plan 中 §1.2 的 "并慢更新??" → Intent **直接更新**（独立处理后的输出即为新的 intent_tokens 传入下一段）。

### Q3：Intent 更新是否需要与 State 交互？

**当前 ISDA 的做法**：intent 的更新路径是 `map cross-attn → motion cross-attn（intent Q × motion_last KV）→ mode self-attn → gated residual`。这里 intent 与 **motion_last**（proposer 的输出特征）交互，而非直接与 state 交互。

**分析：Intent 不需要直接与 State 交互**，理由：
- Intent 和 State 的职责是正交的（空间 vs 时序），直接交互会重新引入耦合
- Intent 需要的"反馈"来自 **预测结果**（通过 proposer 的 motion 输出间接获取），而非 state 的内部表征
- DeMo 中两个流在阶段一完全独立，不存在交互——我们在 AR 设置中也应保持这一独立性
- 如果 intent 需要知道"当前运动状态如何"，这个信息已经包含在 proposer 的 motion 输出中（因为 proposer 已经融合了 state 信息），intent 通过读取 motion 输出即可**间接**获取 state 的信息

**结论**：Intent 更新仅与 **map 上下文** 交互，不直接与 state 或 proposer motion 输出交互。这保持了双流的独立性。如果实验发现 intent 缺少反馈信息，可考虑在 §1.10 中增加可选的 motion cross-attn（intent Q × proposer motion_last KV）作为门控残差更新。

### Q4：seg_embedding 是否需要保留？是否与 time_query 语义重叠？

**分析：seg_embedding 可以移除。**

理由：
- `time_query` 从预计算的 60 步中按段截取，段 0 取 step 0-9，段 5 取 step 50-59。**time_query 本身已经隐含了"当前在第几段"的信息**——段 0 和段 5 的 time_query 值完全不同
- `seg_embedding` 的语义是"第几段"，这与 time_query 的绝对时间位置完全重叠
- 额外的 seg_embedding 是冗余参数，去掉可以简化耦合公式

**修正后的耦合公式**（中间结论，已被 Q7 覆盖为两项形式，见 §1.7）：
```
# —— 已废弃：Q7 将 time_query 合并入 state 后，耦合精简为两项 ——
coupled_query = (
    intent_tokens.unsqueeze(2)     # (B, K, 1, C)
    + state_tokens.unsqueeze(1)    # (B, 1, L, C)  已含时间位置
)                                  # → (B, K, L, C)
```

### Q5：State 的段间传递能否简化？直接用最后时刻的状态？

**问题**：plan 中 state 的更新是"对 K 个 mode 的 motion 取均值再 MLP 映射 `(B, L, C)`"，比较复杂。能否直接用 state 最后一个时刻 `state[:, -1, :]` 即 `(B, C)` 传给下一段？

**分析：可以简化。核心是取 Mamba 末尾状态 `(B, C)` 作为 carry，与下一段的标量时间值一起送入 MLP 做时序展开。**

Mamba 的最后一个时刻的 hidden state 已经聚合了整段的时序信息（SSM 特性），取最后时刻 `(B, C)` 作为 carry 是合理的。

**主方案（推荐）：concat(carry, time_scalar) → MLP**

```
state_carry = state_processed[:, -1, :]              # (B, C) — Mamba 末尾状态
for t in range(L):  # 或等效的批量实现
    time_val = time_scalars[seg_idx * L + t]         # scalar — 绝对时间值
    time_input = time_val.expand(B, 1)               # (B, 1)
    state_next[:, t] = temporal_expand_mlp(
        torch.cat([state_carry, time_input], dim=-1) # (B, C+1)
    )                                                # → (B, C)
# state_next: (B, L, C)
```

优势：
- carry 和时间信息在**不同通道**拼接，MLP 可以**独立处理**内容和时间
- MLP 输入维度为 C+1，前 C 维是内容（carry），最后 1 维是时间，网络可以学到"根据时间值 t 对 carry 做不同的变换"
- 每步产生本质上不同的表征（而非加法偏移），最接近 DeMo 原版
- 首段和后续段使用**同一个** `temporal_expand_mlp`，仅 carry 来源不同

**候补方案 A：MLP(carry + tpe)**

```
tpe = temporal_pos_embed[seg_idx*L:(seg_idx+1)*L]          # (L, C) — 预计算的时序位置编码
state_next = temporal_expand_mlp_v2(state_carry.unsqueeze(1) + tpe)  # (B, L, C)
```

先将 carry 与预计算的 C 维时序位置编码 tpe 广播相加，再过 MLP。非线性变换能在加法偏移基础上产生一定差异，但 MLP 输入空间中 carry 和 tpe 已混合，区分能力弱于主方案。

**候补方案 B：简单广播加法（最简方案）**

```
state_next = state_carry.unsqueeze(1) + tpe                 # (B, L, C)
```

L 步的内容部分完全相同，区分度仅来自 tpe 的加性偏移。最简但表达力最弱。

**方案优先级：主方案 > 候补 A > 候补 B**。优先用主方案，如遇训练不稳定可降级。

**关于 motion 反馈**：state 不从 proposer motion 输出反馈，完全依赖自身独立处理路径，信息流更干净。如实验发现 state 质量不足再考虑。

### Q6：Social 位置来源确认

**确认采用方案 A**：focal 和 others 均更新位置，用两者的新位置计算相对偏移。

具体实现：
- 初始化时，`rel_pos_0 = others_last_obs_pos - focal_last_obs_pos`
- 第 $s$ 段后，focal 预测了新的末端位置 `focal_end_pos`，others 也有新的位置 `others_pos_s`（从 `others_segment_head` 逐段预测）
- 更新相对位置：`rel_pos_s = others_pos_s - focal_end_pos`
- `PE(rel_pos_s)` 注入 social token

语义：**focal 和 others 都在移动，相对位置反映实时的空间关系**。

### Q7：State 流与 time_query 的冗余——能否用 seg_embed 替代 time_query？

**这里需要区分两个层面**：

1. **seg_embed vs time_query**：如 Q4 所述，seg_embed 与 time_query 重叠，应移除 seg_embed
2. **能否完全移除 time_query，仅靠 state + seg_embed？**：**不建议**

理由：
- `time_query` 提供的是**段内 10 步的逐步时间位置区分**：step 0 和 step 9 的 time_query 不同
- `seg_embed` 只是一个标量嵌入（"第几段"），段内 10 步完全相同
- 如果去掉 time_query，段内 10 步的唯一区分来源就是 state_tokens 的段内时序位置编码
- 但 state 的段内位置编码是随训练变化的动态表征，而 time_query 是稳定的绝对时间锚点

**更好的方案**：保留 time_query，移除 seg_embed（Q4 的结论）。

但如果进一步精简，可以这样思考：**time_query 的段内位置信息可以合并到 state 的初始化中**。即每段 state 通过 concat(carry, time_scalar) → MLP 生成：

```
state_next[t] = temporal_expand_mlp(concat(carry, time_scalars[seg_idx*L+t]))
```

其中 `temporal_pos_embed` 是预计算的 60 步绝对时序位置编码。这样 state tokens 本身就携带了时间位置信息，**可以彻底移除独立的 time_query**。

**最终结论**：
- **移除 seg_embed**（与 time_query 冗余）
- **将 time_query 的功能合并到 state 的 temporal_pos_embed 中**，即 state 初始化时使用全局 60 步的绝对时序编码按段截取
- 耦合公式简化为只有两项：`intent + state`

```
coupled_query = (
    intent_tokens.unsqueeze(2)     # (B, K, 1, C)  空间意图
    + state_tokens.unsqueeze(1)    # (B, 1, L, C)  时序动力学（已含时间位置）
)                                  # → (B, K, L, C)
```

这是最精简的形式，且语义完全清晰：**Intent 决定方向（K 维分化），State 决定时序运动轨迹（L 维分化，含绝对时间定位）**。

---

## 五、修正后的架构流程

基于以上 Q&A，修正 §1.5 的架构流程：

```
对于每段 seg_idx = 0, 1, ..., 5：

┌─────────── 独立流处理 ───────────┐
│                                   │
│  Intent 流：                      │
│    intent_tokens 经 map cross-attn│
│    + mode self-attn 独立处理       │
│    → 输出 K 条 coarse 轨迹        │
│      （辅助监督: best-of-K L1+CE）│
│    → 输出即为新 intent_tokens     │
│      （直接更新，无门控）          │
│                                   │
│  State 流：                       │
│    state_tokens 经 social         │
│    cross-attn + 段内 Mamba        │
│    独立处理时序动力学              │
│    → 输出 1 条 dense 轨迹         │
│      （辅助监督: SmoothL1）       │
│                                   │
└─────────── 耦合预测 ────────────┘
│                                   │
│  耦合（仅两项）：                  │
│    intent[:, :, None] +           │
│    state[:, None, :]              │
│    → (B, K, L, C) 混合查询        │
│                                   │
│  Proposer：                       │
│    混合查询 → map/social          │
│    cross-attn → Mamba →           │
│    mode self-attn → output heads  │
│    → seg_pos, seg_scale, ...      │
│    （主监督: reg+cls+Laplace）    │
│                                   │
│  Refiner（可选）：                 │
│    对 proposer 输出残差精修        │
│                                   │
└─────────── 流更新 ──────────────┘
│                                   │
│  State 段间传递：                  │
│    state_carry = state[:, -1, :]  │
│    → (B, C) Mamba末尾状态摘要     │
│    concat(carry, time_scalar[t])  │
│    → MLP → 逐步时序展开           │
│    → (B, L, C) 新 state_tokens    │
│                                   │
│  Intent 已在独立处理中直接更新     │
│                                   │
│  Others 逐段预测：                 │
│    others_input = H_id +          │
│      PE(others_current_pos)       │
│    others_seg_traj =              │
│      segment_head → cumsum        │
│    others_pos ← 段末位置          │
│    （l_others 监督本段预测）      │
│                                   │
│  Social 相对位置更新：             │
│    focal_pos ← 本段 proposer 末端 │
│    rel_pos = others - focal      │
│    H_social = H_id + PE(rel_pos)  │
│                                   │
│  → 传入下一段                     │
└───────────────────────────────────┘
```

---

## 六、修改总结

| 修改项 | 核心变化 | 目的 |
|--------|---------|------|
| 架构范式 | 单流 → 双流持久 + 段内耦合 | 复刻 DeMo 解耦思想到 AR 框架 |
| State 维度 | `(B, K, C)` → `(B, L, C)` | 从 mode 维改为时间维，建模时序动力学 |
| Intent 更新方式 | 门控慢更新 → 直接更新 | Intent 是轨迹主干，需积极响应 |
| Intent 独立处理 | 仅段末精修 → 段内独立处理 | Intent 在耦合前已具备空间意图 |
| State 独立处理 | 无 → social cross-attn + Mamba | State 在耦合前已具备时序状态 |
| 耦合公式 | 四项相加 → 两项（intent + state） | 移除冗余的 seg_embed 和独立 time_query |
| 时间位置信息 | 独立 time_query + seg_embed | 合并入 state 的 temporal_pos_embed |
| 独立监督 | 无 → Intent 辅助轨迹 + State dense 轨迹 | 防止任一流退化 |
| State 段间传递 | motion_last → MLP → 复杂映射 | Mamba 末尾状态 + concat(carry, time) → MLP 逐步展开 |
| Intent-State 交互 | 可能存在 | **无直接交互**，仅在耦合时组合 |
| Social 更新 | 预测 others 轨迹 → 特征复用 + 动态相对位置注入 | 方案 A：focal 和 others 均更新位置，重新计算相对偏移 |

---

## 七、Loss 兼容性分析

当前 ISDA 的损失项和新双流架构的适配情况：

### 7.1 完全兼容（无需修改）

| 损失 | 说明 |
|------|------|
| **l_reg** (SmoothL1 best-of-K) | 耦合后 proposer 仍然输出 `(B, K, 60, 2)` 轨迹，维度与当前一致 |
| **l_cls** (CE + label smoothing) | 耦合后仍然输出 `(B, K)` mode 概率 `pi`，来自 intent 流，兼容 |
| **l_laplace** (Laplace NLL) | 输入为 `y_hat, scal, pi, focal_mask`，维度不变 |
| **l_head** (von Mises heading) | 输入为 `heading_hat (B,K,60), conc (B,K,60)`，维度不变 |
| **l_cont** (段边界速度连续性) | 使用 `traj_segs` list of `(B,K,L,2)`，耦合阶段仍输出逐段轨迹，兼容 |
| **l_reg_prop / l_head_prop / l_laplace_prop** | Proposer/Refiner 结构不变，仅 proposer 内部流程变为双流 + 耦合 |

### 7.2 需要适配

| 损失 | 问题 | 适配方案 |
|------|------|----------|
| **l_phys** (物理一致性) | 当前从 `PhysicsState` 提取 `phys_velocity (B,K,S,2)` 和 `phys_accel (B,K,S,2)`，这些物理量来自 `motion_last` 经 MLP 映射。新方案中 state 流维度为 `(B,L,C)`，不在 K 维度上。 | **方案**：耦合后的 fused feature `(B,K,L,C)` 在每段末尾提取物理量。具体来说，在耦合后的 MLP head 里预测 `vel (B,K,2)` 和 `accel (B,K,2)`，每段累积为 `(B,K,S,2)`。这与当前 `PhysicsState` 的接口一致，无需改 loss 代码。或者，直接从 state 流输出 `(B,L,C)` 在每段末的最后一步提取、通过 broadcasting 扩展到 K 维后过 MLP → `(B,K,2)`。 |

### 7.3 保留且结构简化

| 损失 | 变化 | 说明 |
|------|------|------|
| **l_others** (其他智能体辅助回归) | 预测来源：原 decoder 内 rollout_state → **`others_segment_head(H_id + PE(pos))`** | 仍然逐段预测 others 的 L=10 步位移，与 focal 的 AR 结构一致。6 段拼接得到 `others_trajs (B, N-1, 60, 2)`，l_others 逐段监督。简化在于移除了独立的 `others_rollout_state`，改用固定的 $H_{id}$ + 动态位置编码作为输入，与 social token 更新的“特征复用 + 动态位置注入”哲学一致。loss 计算代码 `_others_loss()` 无需修改，`others_trajs` 的维度与当前完全一致。 |

### 7.4 新增损失

| 新损失 | 说明 | 维度 |
|--------|------|------|
| **l_dense** (State 独立 dense 轨迹) | State 流在耦合前独立输出一条 dense 轨迹（无 mode 区分），与 DeMo 的 `dense_pred` loss 类似。用 SmoothL1 监督，确保 state 流不会退化。 | state 独立输出 `(B, 60, 2)`，GT 为 `(B, 60, 2)` 即 best-mode GT 或 focal GT |
| **l_intent_aux** (Intent 独立辅助) | Intent 流在耦合前通过简单 MLP 每段输出 K 条粗轨迹，用 best-of-K SmoothL1 + CE 监督，确保 intent 流具备空间意图。 | intent 每段输出 `(B, K, L, 2)`，6 段 concat → `(B, K, 60, 2)` + `(B, K)` probs |

#### l_dense 细节

```
# State 流段内 Mamba 输出 → linear head → dense_pos (B, L, 2)
# 六段 concat → (B, 60, 2)
# 与 focal GT (B, 60, 2) 做 SmoothL1
l_dense = F.smooth_l1_loss(dense_pred[mask], gt[mask])
```

注意：dense_pred 是单一轨迹（不区分 mode），因为 state 流维度为 `(B, L, C)` 没有 K 维。这与 DeMo 中的 `dense_pred` 一致，表示"无论哪个意图都必须遵守的平均时序动力学"。

#### l_intent_aux 细节

每段 intent `(B, K, C)` 经独立 MLP 输出本段 L=10 步的粗略轨迹：

```
# Intent 流 (B, K, C) → MLP → coarse_seg (B, K, L, 2)
# 6 段 concat → coarse_traj (B, K, 60, 2)
# pi_aux (B, K) 从 intent 经独立 score head 产生
# best_intent = argmin over K of ADE
# SmoothL1 on best-of-K + CE on pi_aux
l_intent_aux = l_reg_intent + l_cls_intent
```

注意：intent 辅助轨迹是粗略的（只编码空间意图方向），可以用相同的 `_smooth_l1_reg_loss()` 和 `F.cross_entropy()` 实现，权重初期可设为 0.5。

### 7.5 推荐 loss 权重

```python
loss = (
    l_reg                                     # 主回归
    + l_reg_prop                              # proposer 辅助回归（若有 refiner）
    + lambda_heading * l_head                 # heading
    + lambda_heading * l_head_prop
    + l_cls                                   # mode 分类
    + l_laplace                               # Laplace NLL
    + l_laplace_prop
    + lambda_phys * l_phys                    # 物理一致性
    + lambda_cont * l_cont                    # 段边界连续性
    + lambda_dense * l_dense                  # 🆕 state 流独立监督
    + lambda_intent * l_intent_aux            # 🆕 intent 流独立监督
    + lambda_others * l_others                # 保留，改为 others_segment_head 逐段预测
)
```

建议初始权重：`lambda_dense = 1.0`，`lambda_intent = 0.5`。两个新 loss 可在训练初期 warmup（前 5 epoch 线性从 0 增大），给双流足够时间建立各自表征后再施加独立监督。