"""
Context Update module for ISDA.

Two update mechanisms per segment:
  1. Map relative-position update:
       Lane content tokens stay the same; only the additive position encoding
       is recomputed from (lane_center - focal_pred_pos).
       This lets attention naturally focus on lanes near the agent's current
       predicted position.

  2. Social context update (optional):
       Other agents are predicted segment-by-segment with a lightweight MLP.
       Their social tokens are residually updated with the new predicted position.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextUpdate(nn.Module):
    """Manages segment-wise context update.

    Args:
        dim:              hidden dimension (C)
        use_social_update: whether to run lightweight social update
    """

    def __init__(self, dim: int = 128, use_social_update: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.use_social_update = use_social_update

        # ── Map relative-position encoder ────────────────────────────────────
        # Converts 2-D relative offset (lane_center - focal_pos) to C-dim embedding
        self.map_rel_pos_encoder = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # ── Social branch components (others segment-wise prediction) ───────
        # Keep rollout head always-on so l_others can be computed regardless
        # of use_social_update.
        self.others_segment_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 10 * 2),   # predict 10 displacement increments
        )

        # Optional focal-social token update:
        # relative displacement + gated residual + normalization
        if use_social_update:
            self.social_delta_encoder = nn.Sequential(
                nn.Linear(2, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            self.social_gate = nn.Sequential(
                nn.Linear(dim * 2, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
                nn.Sigmoid(),
            )
            self.social_norm = nn.LayerNorm(dim)

    # ────────────────────────────────────────────────────────────────────────
    def update_map_relpos(
        self,
        map_encoding: torch.Tensor,
        lane_centers: torch.Tensor,
        focal_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Recompute map token position encoding based on focal agent's current pos.

        Lane content features are unchanged; only a position correction delta
        is added so attention naturally shifts towards nearby lanes.

        Args:
            map_encoding: (B, M, C) original map token features (no gradient needed)
            lane_centers: (B, M, 2) lane center coordinates in local frame
            focal_pos:    (B, 2)    current focal agent predicted position (detached)
        Returns:
            map_encoding_updated: (B, M, C)
        """
        # Relative offset: (B, M, 2)
        rel_pos = lane_centers - focal_pos.unsqueeze(1)            # (B, M, 2)
        pos_delta = self.map_rel_pos_encoder(rel_pos)              # (B, M, C)
        return map_encoding + pos_delta

    # ────────────────────────────────────────────────────────────────────────
    def update_social(
        self,
        social_token_focal: torch.Tensor,
        others_rollout_state: torch.Tensor,
        others_last_pos: torch.Tensor,
    ):
        """Predict others trajectory and (optionally) update focal social tokens.

        Args:
            social_token_focal:  (B, N_other, C) tokens used by focal cross-attn
            others_rollout_state:(B, N_other, C) state used for others rollout
            others_last_pos: (B, N_other, 2) others' current last position

        Returns:
            social_token_updated:  (B, N_other, C)
            others_rollout_state_next: (B, N_other, C)
            others_last_pos_next:    (B, N_other, 2) end position after this segment
            others_seg_traj:         (B, N_other, 10, 2) predicted trajectory (for aux loss)
        """
        B, N, C = others_rollout_state.shape

        # Predict 10-step position deltas (single-modal, lightweight)
        delta = self.others_segment_head(others_rollout_state)      # (B, N, 20)
        delta = delta.reshape(B, N, 10, 2)                         # (B, N, 10, 2)

        # Convert to absolute positions
        others_seg_traj = others_last_pos.unsqueeze(2) + torch.cumsum(delta, dim=2)  # (B, N, 10, 2)
        others_end_pos = others_seg_traj[:, :, -1]                 # (B, N, 2)

        # Keep rollout state decoupled from focal-social token update.
        others_rollout_state_next = others_rollout_state

        # Optional social token update for focal interaction:
        # relative displacement + gated residual + normalization.
        if self.use_social_update:
            rel_disp = others_end_pos - others_last_pos            # (B, N, 2)
            delta_feat = self.social_delta_encoder(rel_disp)       # (B, N, C)
            gate = self.social_gate(
                torch.cat([social_token_focal, delta_feat], dim=-1)
            )                                                      # (B, N, C)
            social_token_updated = self.social_norm(
                social_token_focal + gate * delta_feat
            )
        else:
            social_token_updated = social_token_focal

        return (
            social_token_updated,
            others_rollout_state_next,
            others_end_pos.detach(),
            others_seg_traj,
        )

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        map_encoding: torch.Tensor,
        social_token_focal: torch.Tensor,
        others_rollout_state: torch.Tensor,
        lane_centers: torch.Tensor,
        focal_pos: torch.Tensor,
        others_last_pos=None,
    ):
        """Full context update for one segment.

        Args:
            map_encoding:    (B, M, C)
            social_token_focal: (B, N_other, C)
            others_rollout_state: (B, N_other, C)
            lane_centers:    (B, M, 2)
            focal_pos:       (B, 2) detached
            others_last_pos: (B, N_other, 2) or None
        Returns:
            map_enc_updated:      (B, M, C)
            social_token_updated: (B, N_other, C)
            others_rollout_state_next: (B, N_other, C)
            others_last_pos_next: (B, N_other, 2) or None
            others_seg_traj:      (B, N_other, 10, 2) or None
        """
        map_enc_updated = self.update_map_relpos(
            map_encoding, lane_centers, focal_pos
        )

        others_last_pos_next = None
        others_seg_traj = None
        others_rollout_state_next = others_rollout_state
        if others_last_pos is not None:
            (
                social_token_updated,
                others_rollout_state_next,
                others_last_pos_next,
                others_seg_traj,
            ) = self.update_social(
                social_token_focal,
                others_rollout_state,
                others_last_pos,
            )
        else:
            social_token_updated = social_token_focal

        return (
            map_enc_updated,
            social_token_updated,
            others_rollout_state_next,
            others_last_pos_next,
            others_seg_traj,
        )
