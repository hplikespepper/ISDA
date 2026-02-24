# ISDA 会话上下文总结（2026-02-22）

## 项目结构
- 工作区：`/mnt/beegfs/home/phuang2023/code/argo2`
- ISDA 代码：`ISDA/Isda/` 目录
- 对比baseline：`DONUT/`（DONUT模型）、`IntentG/`（IntentG模型）、`DeMo_ar/`（DeMo模型）
- 数据：`argo2data/` 和 `ISDA/Isda/data` (symlink)

## ISDA 模型核心文件
- `ISDA/Isda/src/model/isda_model.py` — 模型主体（ISDAModel）
- `ISDA/Isda/src/model/isda_trainer.py` — 训练器（ISDATrainer, PyTorch Lightning）
- `ISDA/Isda/src/model/layers/motion_stream.py` — Motion Stream 解码器
- `ISDA/Isda/src/model/layers/intent_stream.py` — Intent Stream
- `ISDA/Isda/src/model/layers/physics_state.py` — Physics State
- `ISDA/Isda/src/model/layers/context_update.py` — Context Update
- `ISDA/Isda/src/model/layers/heading_loss.py` — von Mises NLL + Laplace NLL
- `ISDA/Isda/conf/config_isda.yaml` — 主配置
- `ISDA/Isda/conf/model/isda_model.yaml` — 模型配置
- `ISDA/Isda/exp_1.sh` — 实验脚本

## 已发现的问题

### 1. l_cls 分类损失过高（5.6 vs 其他模型~1.7）
**根因分析：**
- **模式坍缩**：pi_entropy=0.087，理论上限ln(6)≈1.79，仅4.8%
- **minADE6≈minADE1**（4.13≈4.18），6个模式完全没起作用
- **endpoint NLL 绝对值过大**：AR累积误差导致seg5_fde=10.28
- **原pi_head信号弱**：仅消费intent_tokens，看不到轨迹

### 2. l_others 损失过大（6.55）
- 已发现是坐标错配问题，用户说已修复

### 3. IntentG vs ISDA 分类损失对比
- IntentG 用 `F.cross_entropy(pi, best_mode, label_smoothing=0.2)` → ~1.7
- ISDA 用 DONUT-style mixture NLL `-logsumexp(log_pi - nll.detach())` → ~5.6
- DONUT 原版也用 mixture NLL 但其回归精度足够好所以值合理

方案 1：切换为 Cross-Entropy 分类损失（参考 IntentG）：当前 ISDA 使用 DONUT 的 mixture NLL，但 DONUT 的回归头精度足以支撑 endpoint NLL 在合理范围内，而 ISDA 的 AR 累积误差使 endpoint NLL 偏大，导致 mixture NLL 公式的下界本身就高。
方案 2：添加 Entropy 正则化：原理：直接惩罚 pi 分布坍缩，鼓励多模式探索。
方案 3：用全轨迹 NLL 替代 Endpoint-Only NLL（改良 DONUT 公式）。原理：当前 _classification_loss 只看最后一个时间步（T=59）的 endpoint NLL。在 AR 结构下 seg5 误差最大，导致 NLL 异常高。改为全轨迹平均 NLL 可显著降低 NLL 的绝对值。
方案 4：增强 pi_head 输入（参考 DONUT 的 pi 来源）**已做**

### 4. ISDA 回归精度远低于 DeMo_ar（seg1_ade 即 4.6× 差距）
**ISDA vs DeMo_ar 验证集对比：**
| 指标 | DeMo_ar | ISDA | 差距 |
|------|---------|------|------|
| seg1_ade | 0.12 | 0.55 | 4.6× |
| seg6_ade | 1.67 | 9.12 | 5.5× |
| minADE6 | 0.67 | 4.13 | 6.2× |
| minFDE6 | 1.33 | 10.27 | 7.7× |
| reg_loss (smooth_l1) | 0.20 | — | — |
| l_reg (Laplace NLL) | — | 1.92 | — |

**根因分析（seg1 就差 4.6×，说明问题不仅在 AR 累积）：**

1. **Physics State 信息瓶颈（★★★★★）**：DeMo_ar 的 state_update 是 `128→128→128` 全秩变换，保留前段 segment_query 最后一步的全部 128 维特征。ISDA 原将 128 维压缩到 `pos(2)+vel(2)+acc(2)+summary(32)=38维`。**已扩到 128 维**：`pos(2)+vel(2)+acc(2)+summary(122)=128维`，消除信息瓶颈
2. **缺少 smooth_l1 loss（★★★★）**：DeMo_ar 同时用 `smooth_l1 + Laplace NLL` 双重监督。纯 NLL 训练下 scale 可以过大，使 `|y-ŷ|/σ` 很小，从而"吸收"位置误差而不被惩罚，削弱回归头学习精确位置的梯度信号。**已修复**
3. **Scale 跨段累加（★★★）**：DeMo_ar 每段独立计算 `F.elu_(scale_head(x)) + 1.0 + 1e-4`。ISDA 在段内 cumsum + 跨段累加，后段 scale 过大。
4. **delta_head 容量不足（★★）**：ISDA `128→64→2`（64 hidden） vs DeMo_ar `128→128→2`（128 hidden）。
5. **Laplace scale 梯度处理差异（★★）**：DONUT 在 `torch.no_grad()` 下 clamp scale，ISDA 原来在梯度图内 clamp。**已修复**

### 5. DONUT vs ISDA 回归损失设计对比
- DONUT 和 ISDA 的回归损失本质一致：纯 Laplace NLL + Von Mises NLL
- DONUT 能 work 因为有 proposer + refiner 共 4 个 reg loss 项 + over-prediction 提供更强监督
- DeMo_ar 通过额外的 smooth_l1 提供 scale-free 的直接位置监督
- ISDA 原设计缺乏 scale-free 的位置监督，**已加 smooth_l1 修复**

## 已实施的代码修改

### 修改 1：pi_head 增强（isda_model.py）
**之前**：`pi_logit = self.pi_head(intent_tokens)` — 仅看 intent tokens
**现在**：pi 从 motion stream 全局轨迹特征获得，支持两种模式：

```python
# pi_mode="fusion"（默认）: intent(Q) attend to 6段motion_last(KV), 拼接后预测
pi_input = cat([intent_tokens, motion_agg], dim=-1)  # (B,K,2C)
pi_logit = self.pi_head(pi_input)

# pi_mode="motion": 纯motion流，可学习query attend to motion_last
motion_agg = pi_motion_temporal_attn(pi_motion_query, motion_kv)
pi_logit = self.pi_head(motion_agg)
```

新增模块：`pi_motion_aggregator`(Cross_Block) 或 `pi_motion_temporal_attn` + `pi_motion_query`
配置：`model.target.model.pi_mode: fusion | motion`

### 修改 2：Motion Stream cross-attn 顺序 + Mode 交互（motion_stream.py）
**之前**：Intent → Social → Map → BiMamba（各mode独立，无交互）
**现在**：Map → Social → Mode → BiMamba

关键变化：原 `intent_cross_attn` 改为 `mode_cross_attn`：
```python
# 之前：每个mode只看自己的intent (B*K, 1, C) — 无模式间交互
intent_flat = intent_tokens.reshape(B*K, 1, C)

# 现在：每个mode看到所有K个intent tokens (B*K, K, C) — 模式间交互
intent_all_modes = intent_tokens.unsqueeze(1).expand(-1,K,-1,-1).reshape(B*K, K, C)
```

顺序理由：先 Map+Social grounding，再 Mode conditioning 做模式分化。

### 修改 3：配置文件更新（isda_model.yaml）
新增 `pi_mode: fusion` 参数，新增 `motion_mode: base` 参数。

### 修改 4：跨段 Temporal Attention（motion_stream.py + isda_model.py）
新增配置参数 `motion_mode`，支持两种模式：

| `motion_mode` | 行为 | 信息流 |
|---|---|---|
| `"base"`（默认） | 当前设计，跨段信息仅通过 physics state | 128 维（无瓶颈） |
| `"temporal_attn"` | BiMamba 之后加跨段 temporal cross-attn | 当前段每个 timestep 直接 attend 到所有历史段的完整 128 维 motion_last |

**motion_stream.py 改动：**
- `__init__` 新增 `motion_mode` 参数；条件初始化 `temporal_cross_attn`（2 层 Cross_Block）
- `forward()` 新增 `motion_history` 参数；在 BiMamba 输出后、output heads 之前：Q=当前段 motion_query `(B*K, L, C)` attend to KV=所有历史段 motion_last `(B*K, num_prev, C)`
- KV cache 渐进累积：seg0 无历史、seg1 看 seg0、...、seg5 看 seg0-4

**isda_model.py 改动：**
- `ISDAModel.__init__` 新增 `motion_mode` 参数，传递给 `MotionStream`
- AR 循环中用 `torch.stack(motion_lasts)` 构建 `motion_history` 并传入

### 修改 5：Laplace NLL scale 梯度处理修复（heading_loss.py）
**之前**：`scale = scale.clamp(min=1e-6)` — clamp 参与梯度图
**现在**（DONUT 一致）：
```python
scale = scale.clone()
with torch.no_grad():
    scale.clamp_(min=1e-6)
```
同时移除了 `_classification_loss` 中的冗余 `scal_end.clamp(min=1e-6)`（`laplace_nll` 内部已处理）。

### 修改 6：新增 SmoothL1 辅助回归损失（isda_trainer.py）
**新增 `_smooth_l1_reg_loss` 方法**，提供 scale-free 的直接位置监督（参考 DeMo_ar）：
```python
def _smooth_l1_reg_loss(self, y_hat, y, focal_mask, best_intent):
    y_hat_best = y_hat[batch_idx, best_intent]
    reg_mask = focal_mask.unsqueeze(-1).expand_as(y)
    return F.smooth_l1_loss(y_hat_best[reg_mask], y[reg_mask])
```

**总损失更新：**
```python
loss = l_reg + l_reg_prop + l_smooth + l_cls + λ_phys * l_phys + λ_cont * l_cont + λ_others * l_others
```
`l_smooth` 权重为 1.0（与 DeMo_ar 一致），`l_reg_prop` 为 proposer 辅助回归损失。

### 修改 7：预测头升级为 DONUT 同款 MLPLayer（motion_stream.py）
**之前**：`nn.Sequential(Linear(dim, hidden), GELU, Linear(hidden, out))` 各头 hidden 不一（64 或 128）
**现在**：统一使用 DONUT 的 `MLPLayer: Linear(dim, dim) → LayerNorm(dim) → ReLU → Linear(dim, out)`

新增共享 `joint_mlp: MLPLayer(dim, dim, dim)` + `feats_head: MLPLayer(dim, dim, dim)`

| 预测头 | 之前 | 现在（DONUT 同款） |
|---|---|---|
| delta_head | `128→128→2` (GELU) | `MLPLayer(128, 128, 2)` (LN+ReLU) |
| scale_head | `128→64→2` (GELU) | `MLPLayer(128, 128, 2)` (LN+ReLU) |
| heading_head | `128→64→1` (GELU) | `MLPLayer(128, 128, 1)` (LN+ReLU) |
| conc_head | `128→64→1` (GELU) | `MLPLayer(128, 128, 1)` (LN+ReLU) |

### 修改 8：DONUT 同款 Refiner（motion_stream.py + isda_model.py + isda_trainer.py）
**新增 `MotionRefiner` 模块**，DONUT 风格的 per-segment 残差修正：

**架构：**
```
proposer_features (B,K,L,C) + proposed_pos/heading (detached)
    → proposal_encoder: MLPLayer(3, dim, dim)
    → fuse_proj: MLPLayer(2*dim, dim, dim)
    → Map cross-attn (2 blocks)
    → Social cross-attn (2 blocks)
    → Mode cross-attn (2 blocks)
    → BiMamba (2 blocks)
    → joint_mlp + output heads:
        pos:     proposed_pos.detach() + delta_correction (残差)
        heading: proposed_heading.detach() + heading_correction (残差)
        scale:   0.1 + elu(raw) + 1.0  (独立预测，无 cumsum)
        conc:    1/(0.02 + elu(raw) + 1.0) (独立预测)
```

**梯度流设计（与 DONUT 一致）：**
- `proposer_features` → refiner：梯度回传到 proposer ✓
- `proposed_pos/heading` → refiner：detached（不回传）✓

**AR 循环中的状态传递：**
- `last_pos`：使用 **refined** 位置（refiner 修正后的）
- Physics state：使用 **proposer** 的 motion_last（保持与 proposer 一致）
- Intent refine：使用 **proposer** 的 motion_last
- Pi 计算：使用 **proposer** 的 motion_lasts

**损失：**
- `l_reg`：refiner 输出的 Laplace NLL + VonMises NLL（主损失）
- `l_reg_prop`：proposer 输出的同款损失（辅助）
- `l_smooth`：refiner 输出的 SmoothL1
- `l_phys`：使用 proposer 的 traj_segs（velocity/accel 头在 proposer 上）
- `l_cont`：使用 refiner 的 traj_segs（检查最终轨迹连续性）

配置：`model.target.model.use_refiner: True`（默认开启）

## 尚未实施的方案（待后续实验验证）

### 分类损失改进
1. **方案1**：切换为 cross-entropy (`F.cross_entropy(pi, best_intent, label_smoothing=0.2)`)
2. **方案2**：entropy 正则化 `loss -= lambda_entropy * entropy`
3. **方案3**：全轨迹 NLL 替代 endpoint-only NLL
4. **推荐组合**：方案1 + 方案2（CE + entropy bonus）

### 回归精度改进
- ~~**Physics State 瓶颈放宽**~~：**已完成** — `summary_dim=122`，总维度 128，完全消除瓶颈
- ~~**delta_head 扩容**~~：**已完成** — 所有预测头统一为 DONUT 同款 `MLPLayer(128, 128, out)`
- **Scale 跨段累加**：改为段独立计算（类似 DeMo_ar）
- ~~**Refiner**~~：**已完成** — DONUT 同款 per-segment refiner

### 其他待验证
- `intent_coarse_to_fine: True` 的效果（exp_1.sh 已有对比实验）
- `detach_intent_input_mode` 的不同设置
- `motion_mode: temporal_attn` vs `base` 的效果

## DONUT pi 机制参考
DONUT 的 pi 来自最后一个 AR 步骤的 decoder token，通过 temporal attention 的 KV cache **隐式看到了完整轨迹**（所有历史 AR 步的中间表征）。pi 和轨迹输出头**共享 joint_mlp 特征**。还有专门的 ModeAttention 层做模式间交互。

## DONUT 回归精度强的原因
1. **KV Cache 全时序上下文**：每个 AR 步通过深层注意力直接 attend 到所有历史 token 的完整 128 维特征，vs ISDA 现已扩展到 128 维 physics state（无瓶颈）
2. **Joint MLP 一次性输出 10 步**：token 内天然保持时空一致性，vs ISDA 逐步独立预测
3. ~~**Proposer → Refiner 两阶段纠错**~~：**ISDA 已实现** DONUT 同款 per-segment refiner
4. **Over-prediction 多尺度监督**：每 token 预测 20 步（实际用 10 步），重叠部分提供额外监督（ISDA 暂不使用）
5. **梯度流连续**：KV cache 让梯度在时序上连续回传，vs ISDA 段边界 `detach()` 截断

## 运行命令
```bash
cd /mnt/beegfs/home/phuang2023/code/argo2/ISDA/Isda
# 默认实验
python train_isda.py gpus=4 batch_size=16 datamodule.target.data_root=data/DeMo_processed

# 指定 pi_mode
python train_isda.py model.target.model.pi_mode=motion output=exp_pi_motion

# 指定 motion_mode
python train_isda.py model.target.model.motion_mode=temporal_attn output=exp_temporal_attn

# 指定 use_refiner
python train_isda.py model.target.model.use_refiner=False output=exp_no_refiner

# 通过 exp_1.sh 运行
bash exp_1.sh
```


