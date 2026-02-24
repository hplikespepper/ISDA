# SESSION CONTEXT 2 (ISDA)

## 1) 本次改动动机（为什么改）

在 smoke 对比中：
- use_social_update=False 时，val/l_others 约 3.9（接近 DeMo_ar）
- use_social_update=True 时，val/l_others 飙到约 191

说明 social 更新路径存在不稳定闭环，导致 other 轨迹误差被逐段放大。

---

## 2) 主要问题定位（改前）

改前实现中，social token 同时承担两种角色：
1. 给 focal agent 做 social cross-attn 感知
2. 作为 other agent 下一段轨迹预测输入

并且每段用绝对位置 others_end_pos 残差回写 social token，形成闭环：
- 预测误差 -> 写回 token -> 下一段再用于预测 -> 误差累积放大

这与最初设计目标（social 更新主要服务 focal 感知）不一致。

---

## 3) 已实施方案（改后）

### A. 相对位移更新（替代绝对位置回写）
- social 更新从 others_end_pos 改为相对位移：
  rel_disp = others_end_pos - others_last_pos

### B. 门控 + 归一化
- 对 social 更新增加 gated residual（sigmoid gate）
- 更新后做 LayerNorm，降低尺度漂移和段间累积爆炸

### C. 状态解耦（关键）
- 拆分两路状态：
  - social token for focal（仅用于 focal 感知）
  - others rollout state（仅用于 other 轨迹滚动预测）
- 防止 focal 感知 token 反向驱动 other 轨迹预测形成强耦合。

---

## 4) 具体改动文件

1. src/model/layers/context_update.py
- update_social 接口改为：
  - 输入：social_token_focal, others_rollout_state, others_last_pos
  - 输出：social_token_updated, others_rollout_state_next, others_last_pos_next, others_seg_traj
- 新增模块（use_social_update=True 时）：
  - social_delta_encoder
  - social_gate
  - social_norm
- others 轨迹预测始终使用 others_rollout_state
- social 更新使用相对位移 + 门控 + LayerNorm

2. src/model/isda_model.py
- AR 循环中新增并维护两路变量：
  - social_others_for_focal
  - others_rollout_state
- context_update 调用改为传入两路状态
- focal social cross-attn 仅使用 social_others_for_focal

---

## 5) 语义澄清

- social_others_for_focal（isda_model 里的变量）
  = 传入 context_update 的 social_token_focal（同一数据，不同作用域命名）
- others_rollout_state 是独立于上面这一路的状态，不再混用

---

## 6) 当前预期效果

- use_social_update=True 时，l_others 不应再出现原先那种明显异常放大
- other 轨迹仍可 6 段滚动（依赖 others_last_pos + delta rollout）
- focal 仍可获得更新后的 social 感知信息

---

## 7) 下一会话建议优先验证

1. 用同一 smoke 配置对比：
- use_social_update=True
- use_social_update=False

2. 重点看：
- val/l_others
- 各段 seg*_ade / seg*_fde
- 是否仍出现 True 远大于 False 的异常

3. 若仍偏大，可继续收紧：
- 降低 gate 初始开度（bias 设更负）
- 对 rel_disp 做尺度裁剪或标准化
- 给 social update 增加系数 alpha（如 0.1）
