"""
Context Update module for ISDA (plan_revised §2).

Two update mechanisms per segment:
  1. Map update: K/V (encoder output) stays fixed. Only query-side position
     encoding is recomputed from (lane_center - focal_pred_pos).

  2. Social update: Agent identity features H_id stay fixed across segments.
     Social tokens are rebuilt each segment:
       H_social = H_id + PE(others_pos - focal_pos)

     Others positions are updated via segment-wise prediction:
       others_segment_head(H_id + PE(others_current_pos)) → delta → cumsum
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextUpdateV2(nn.Module):
    """Segment-wise context update with feature reuse + dynamic position injection."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim

        # ── Map query-side position encoder ──────────────────────────────────
        # Converts 2-D relative offset (lane_center - focal_pos) to C-dim
        self.map_query_pe = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # ── Social position encoder ─────────────────────────────────────────
        # Converts relative position (others_pos - focal_pos) to C-dim
        self.social_pe = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # ── Others segment-wise prediction ──────────────────────────────────
        # Input: H_id + PE(others_current_pos) → 10 displacement increments
        self.others_pos_pe = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.others_segment_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 10 * 2),  # predict 10 displacement increments
        )

    # ────────────────────────────────────────────────────────────────────────
    def build_map_query_pe(
        self,
        lane_centers: torch.Tensor,
        focal_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Build query-side position encoding for map cross-attention.

        Args:
            lane_centers: (B, M, 2)
            focal_pos:    (B, 2) or (B, K, 2) detached
        Returns:
            map_query_pe: (B, M, C) or (B, K, M, C) positional encoding to add to query
        """
        if focal_pos.dim() == 2:
            rel_pos = lane_centers - focal_pos.unsqueeze(1)  # (B, M, 2)
        else:
            rel_pos = lane_centers.unsqueeze(1) - focal_pos.unsqueeze(2)  # (B, K, M, 2)
        return self.map_query_pe(rel_pos)

    # ────────────────────────────────────────────────────────────────────────
    def build_social_tokens(
        self,
        h_id: torch.Tensor,
        others_pos: torch.Tensor,
        focal_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Build social tokens for this segment.

        Social = identity feature + relative position encoding.

        Args:
            h_id:       (B, N, C) frozen identity features from encoder
            others_pos: (B, N-1, 2) others' current positions
            focal_pos:  (B, 2) or (B, K, 2) focal agent's current predicted position
        Returns:
            social_tokens: (B, N, C) or (B, K, N, C) with focal (index 0) + others
        """
        B, N, C = h_id.shape

        if N > 1:
            if focal_pos.dim() == 2:
                # Others relative position encoding
                rel_pos_others = others_pos - focal_pos.unsqueeze(1)  # (B, N-1, 2)
                pe_others = self.social_pe(rel_pos_others)  # (B, N-1, C)

                # Focal: zero relative position
                pe_focal = torch.zeros(B, 1, C, device=h_id.device)

                pe = torch.cat([pe_focal, pe_others], dim=1)  # (B, N, C)
                return h_id + pe  # (B, N, C)
            else:
                K = focal_pos.size(1)
                rel_pos_others = others_pos.unsqueeze(1) - focal_pos.unsqueeze(2)  # (B, K, N-1, 2)
                pe_others = self.social_pe(rel_pos_others)  # (B, K, N-1, C)
                
                pe_focal = torch.zeros(B, K, 1, C, device=h_id.device)
                pe = torch.cat([pe_focal, pe_others], dim=2)  # (B, K, N, C)
                return h_id.unsqueeze(1) + pe  # (B, K, N, C)
        else:
            if focal_pos.dim() == 2:
                return h_id
            else:
                K = focal_pos.size(1)
                return h_id.unsqueeze(1).expand(-1, K, -1, -1)

    # ────────────────────────────────────────────────────────────────────────
    def predict_others(
        self,
        h_id_others: torch.Tensor,
        others_current_pos: torch.Tensor,
    ):
        """Predict others' trajectories for this segment.

        Args:
            h_id_others:       (B, N-1, C) others' identity features
            others_current_pos:(B, N-1, 2) others' current positions
        Returns:
            others_seg_traj:    (B, N-1, 10, 2) predicted trajectory
            others_end_pos:     (B, N-1, 2) end position (detached)
        """
        B, N, C = h_id_others.shape

        # Input: identity + position encoding
        pos_pe = self.others_pos_pe(others_current_pos)  # (B, N, C)
        others_input = h_id_others + pos_pe  # (B, N, C)

        # Predict displacement increments
        delta = self.others_segment_head(others_input)  # (B, N, 20)
        delta = delta.reshape(B, N, 10, 2)  # (B, N, 10, 2)

        # Convert to absolute positions via cumsum
        others_seg_traj = others_current_pos.unsqueeze(2) + torch.cumsum(
            delta, dim=2
        )  # (B, N, 10, 2)
        others_end_pos = others_seg_traj[:, :, -1].detach()  # (B, N, 2)

        return others_seg_traj, others_end_pos

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        map_encoding: torch.Tensor,
        h_id: torch.Tensor,
        lane_centers: torch.Tensor,
        focal_pos: torch.Tensor,
        others_current_pos: torch.Tensor = None,
    ):
        """Full context update for one segment.

        Args:
            map_encoding:      (B, M, C)
            h_id:              (B, N, C) frozen identity features
            lane_centers:      (B, M, 2)
            focal_pos:         (B, 2) detached
            others_current_pos:(B, N-1, 2) or None
        Returns:
            map_query_pe:       (B, M, C) to be added to query side in cross-attn
            social_tokens:      (B, N, C) rebuilt social tokens
            others_end_pos:     (B, N-1, 2) or None
            others_seg_traj:    (B, N-1, 10, 2) or None
        """
        # Map: only compute query-side PE (K/V from encoder stay unchanged)
        map_qpe = self.build_map_query_pe(lane_centers, focal_pos)

        # Social: rebuild tokens with dynamic position
        N = h_id.size(1)
        if others_current_pos is not None and N > 1:
            social_tokens = self.build_social_tokens(
                h_id, others_current_pos, focal_pos
            )
            others_seg_traj, others_end_pos = self.predict_others(
                h_id[:, 1:], others_current_pos
            )
        else:
            social_tokens = h_id
            others_seg_traj = None
            others_end_pos = None

        return (
            map_qpe,
            social_tokens,
            others_end_pos,
            others_seg_traj,
        )
