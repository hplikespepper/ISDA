"""
Motion Stream for ISDA.

Per-segment decoding with:
  1. Map cross-attention (scene grounding)
  2. Social cross-attention (interaction awareness)
    3. Mode self-attention (inter-mode interaction on mode dimension)
  4. Intra-segment BiMamba
  5. Output heads (DONUT-style MLPLayer): joint_mlp → delta, scale, heading, conc

Optional DONUT-style per-segment refiner (MotionRefiner):
  Takes proposed trajectory + proposer features → residual corrections
  for position and heading, plus independent scale and concentration.

Segment query is built as:
  segment_query = time_query + seg_embed + state_token + intent_token
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_blocks import Cross_Block, Block
from .mamba.vim_mamba import create_block

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from timm.models.layers import DropPath


class MLPLayer(nn.Module):
    """DONUT-style MLP: Linear → LayerNorm → ReLU → Linear."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class MotionStream(nn.Module):
    """Per-segment motion decoder.

    Handles one segment (10 time-steps) in the AR loop.
    Does NOT maintain any persistent state - that lives in the caller.
    """

    def __init__(
        self,
        dim: int = 128,
        num_modes: int = 6,
        num_segments: int = 6,
        segment_len: int = 10,
        motion_mode: str = "base",
        return_refiner_features: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modes = num_modes
        self.num_segments = num_segments
        self.segment_len = segment_len
        self.motion_mode = motion_mode
        self.return_refiner_features = return_refiner_features

        valid_motion_modes = {"base", "temporal_attn"}
        if self.motion_mode not in valid_motion_modes:
            raise ValueError(
                f"Invalid motion_mode: {self.motion_mode}. "
                f"Choose from {sorted(valid_motion_modes)}"
            )

        # ── Segment query construction ───────────────────────────────────────
        # Per-segment positional embedding (6 segments)
        self.seg_embed = nn.Embedding(num_segments, dim)

        # ── Mode self-attention (IntentG-style inter-mode interaction) ───
        # Self-attention is applied on mode dimension for each time-step.
        self.mode_self_attn = nn.ModuleList(
            [Block(dim=dim) for _ in range(2)]
        )
        # Per-mode identity embedding as anchor in self-attn (Fix 3)
        self.mode_id_embed = nn.Embedding(num_modes, dim)

        # ── Social cross-attention ───────────────────────────────────────────
        self.social_cross_attn = nn.ModuleList(
            [Cross_Block(dim=dim) for _ in range(2)]
        )

        # ── Map cross-attention ──────────────────────────────────────────────
        self.map_cross_attn = nn.ModuleList(
            [Cross_Block(dim=dim) for _ in range(2)]
        )

        # ── Intra-segment BiMamba ────────────────────────────────────────────
        self.segment_mamba = nn.ModuleList(
            [
                create_block(
                    d_model=dim,
                    layer_idx=i,
                    drop_path=0.2,
                    bimamba=False,
                    rms_norm=True,
                )
                for i in range(2)
            ]
        )
        self.mamba_norm = RMSNorm(dim, eps=1e-5)
        self.mamba_drop_path = DropPath(0.2)

        # ── Cross-segment temporal attention (optional) ────────────────────
        if self.motion_mode == "temporal_attn":
            # Q = current segment motion_query (B*K, L, C)
            # KV = all previous segments' motion_last (B*K, num_prev, C)
            self.temporal_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )

        # ── Output heads (DONUT-style MLPLayer) ──────────────────────────────
        self.joint_mlp = MLPLayer(dim, dim, dim)       # shared feature transform
        self.delta_head = MLPLayer(dim, dim, 2)        # position delta
        self.scale_head = MLPLayer(dim, dim, 2)        # Laplace scale
        self.heading_head = MLPLayer(dim, dim, 1)      # heading
        self.conc_head = MLPLayer(dim, dim, 1)         # Von-Mises concentration
        if self.return_refiner_features:
            self.feats_head = MLPLayer(dim, dim, dim)  # features for refiner

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        time_query: torch.Tensor,
        intent_tokens: torch.Tensor,
        state_token: torch.Tensor,
        social_encoding: torch.Tensor,
        map_encoding: torch.Tensor,
        last_pos: torch.Tensor,
        seg_idx: int,
        social_mask=None,
        map_mask=None,
        last_scale_end=None,
        motion_history=None,
    ):
        """Decode one segment.

        Args:
            time_query:      (B, L, C)   time embeddings for this segment
            intent_tokens:   (B, K, C)   current intent tokens
            state_token:     (B, K, C)   carry-over motion state
            social_encoding: (B, N, C)   (possibly updated) social context
            map_encoding:    (B, M, C)   (possibly updated) map context
            last_pos:        (B, K, 2)   last position for each mode
            seg_idx:         int          current segment index 0-5
            social_mask:     (B, N) bool  True = ignore (key_padding_mask)
            map_mask:        (B, M) bool  True = ignore
            last_scale_end:  (B, K, 2) or None; for cumulative scale continuity
            motion_history:  (B, K, num_prev, C) or None; previous segments'
                             motion_last features for temporal cross-attn.
                             Only used when motion_mode="temporal_attn".

        Returns:
            seg_pos:             (B, K, L, 2)
            seg_scale:           (B, K, L, 2)
            seg_heading:         (B, K, L)
            seg_conc:            (B, K, L)
            motion_last:         (B, K, C)   last-step motion query (for intent feedback)
            scale_end:           (B, K, 2)
            proposer_features:   (B, K, L, C) features for refiner, or None
        """
        B, L, C = time_query.shape
        K = intent_tokens.size(1)
        N = social_encoding.size(1)
        M = map_encoding.size(1)

        # ── Build segment query (B, K, L, C) ────────────────────────────────
        seg_emb = self.seg_embed.weight[seg_idx]                    # (C,)

        # time_query: (B, L, C) → broadcast over modes
        segment_query = (
            time_query.unsqueeze(1)                 # (B, 1, L, C)
            + seg_emb.view(1, 1, 1, C)             # (1, 1, 1, C)
            + state_token.unsqueeze(2)             # (B, K, 1, C)
            + intent_tokens.unsqueeze(2)           # (B, K, 1, C)
        )                                          # (B, K, L, C)

        # Flatten B×K for parallel processing
        motion_query = segment_query.reshape(B * K, L, C)           # (B*K, L, C)

        # ── 1) Map cross-attn (scene grounding first) ────────────────────────
        map_expanded = (
            map_encoding.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, M, C)
        )
        map_mask_exp = None
        if map_mask is not None:
            map_mask_exp = map_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, M)
        for blk in self.map_cross_attn:
            motion_query = blk(
                motion_query, map_expanded, key_padding_mask=map_mask_exp
            )

        # ── 2) Social cross-attn ─────────────────────────────────────────────
        social_expanded = (
            social_encoding.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, N, C)
        )
        social_mask_exp = None
        if social_mask is not None:
            social_mask_exp = social_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, N)
        for blk in self.social_cross_attn:
            motion_query = blk(
                motion_query, social_expanded, key_padding_mask=social_mask_exp
            )

        # ── Intra-segment BiMamba ────────────────────────────────────────────
        residual = None
        for blk in self.segment_mamba:
            motion_query, residual = blk(motion_query, residual)

        fused_fn = rms_norm_fn if isinstance(self.mamba_norm, RMSNorm) else layer_norm_fn
        motion_query = fused_fn(
            self.mamba_drop_path(motion_query),
            self.mamba_norm.weight,
            self.mamba_norm.bias,
            eps=self.mamba_norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )                                                            # (B*K, L, C)

        # ── 3) Mode self-attn (inter-mode interaction) ───────────────────────
        # For each time-step, run self-attn across K modes (IntentG-style).
        # Add mode_id_embedding as anchor to prevent permutation-equivariant
        # averaging when inputs are similar (Fix 3).
        motion_query_mode = (
            motion_query.reshape(B, K, L, C)
            .permute(0, 2, 1, 3)                                   # (B, L, K, C)
            .reshape(B * L, K, C)                                  # (B*L, K, C)
        )
        mode_id = self.mode_id_embed.weight.unsqueeze(0).expand(B * L, -1, -1)  # (B*L, K, C)
        motion_query_mode = motion_query_mode + mode_id
        for blk in self.mode_self_attn:
            motion_query_mode = blk(motion_query_mode)
        motion_query = (
            motion_query_mode.reshape(B, L, K, C)
            .permute(0, 2, 1, 3)                                   # (B, K, L, C)
            .reshape(B * K, L, C)                                  # (B*K, L, C)
        )

        motion_query_bkl = motion_query.reshape(B, K, L, C)         # (B, K, L, C)

        # ── Cross-segment temporal attention (if enabled) ────────────────────
        if self.motion_mode == "temporal_attn" and motion_history is not None:
            # motion_history: (B, K, num_prev, C)
            num_prev = motion_history.size(2)
            # Flatten B*K for attention
            q = motion_query_bkl.reshape(B * K, L, C)              # (B*K, L, C)
            kv = motion_history.reshape(B * K, num_prev, C)        # (B*K, num_prev, C)
            for blk in self.temporal_cross_attn:
                q = blk(q, kv)
            motion_query_bkl = q.reshape(B, K, L, C)               # (B, K, L, C)

        # ── Output heads (DONUT-style) ───────────────────────────────────────
        feat = self.joint_mlp(motion_query_bkl)                      # (B, K, L, C)
        proposer_features = self.feats_head(feat) if self.return_refiner_features else None

        seg_delta = self.delta_head(feat)                            # (B, K, L, 2)

        # Scale: independent per timestep (DeMo_ar style)
        seg_scale_raw = self.scale_head(feat)                        # (B, K, L, 2)
        seg_scale = F.elu(seg_scale_raw, alpha=1.0) + 1.0 + 1e-4     # (B, K, L, 2)
        
        scale_end = seg_scale[:, :, -1]                             # (B, K, 2)

        seg_heading = self.heading_head(feat).squeeze(-1)            # (B, K, L)
        seg_conc_raw = self.conc_head(feat).squeeze(-1)              # (B, K, L)
        seg_conc = 1.0 / (0.02 + F.elu(seg_conc_raw) + 1.0)        # (B, K, L)

        # Absolute positions via cumsum of relative deltas
        seg_pos = last_pos.unsqueeze(2) + torch.cumsum(seg_delta, dim=2)  # (B, K, L, 2)

        motion_last = motion_query_bkl[:, :, -1]                    # (B, K, C)

        return (
            seg_pos,
            seg_scale,
            seg_heading,
            seg_conc,
            motion_last,
            scale_end,
            proposer_features,
        )


class MotionRefiner(nn.Module):
    """DONUT-style per-segment motion refiner.

    Takes proposed trajectory + proposer features, applies its own
    cross-attention (map, social, mode) + BiMamba, and outputs:
      - Residual corrections for position and heading (on detached proposals)
      - Independent scale and concentration predictions
    """

    def __init__(
        self,
        dim: int = 128,
        num_modes: int = 6,
        segment_len: int = 10,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modes = num_modes
        self.segment_len = segment_len

        # Encode proposed trajectory: pos(2) + heading(1) = 3D per step
        self.proposal_encoder = MLPLayer(3, dim, dim)

        # Fuse proposer features + proposal encoding  →  refiner query
        self.fuse_proj = MLPLayer(dim * 2, dim, dim)

        # ── Cross-attention blocks ───────────────────────────────────────────
        self.map_cross_attn = nn.ModuleList(
            [Cross_Block(dim=dim) for _ in range(2)]
        )
        self.social_cross_attn = nn.ModuleList(
            [Cross_Block(dim=dim) for _ in range(2)]
        )
        self.mode_self_attn = nn.ModuleList(
            [Block(dim=dim) for _ in range(2)]
        )
        # Per-mode identity embedding for refiner self-attn (Fix 3)
        self.mode_id_embed = nn.Embedding(num_modes, dim)

        # ── Intra-segment BiMamba ────────────────────────────────────────────
        self.segment_mamba = nn.ModuleList(
            [
                create_block(
                    d_model=dim,
                    layer_idx=i,
                    drop_path=0.2,
                    bimamba=False,
                    rms_norm=True,
                )
                for i in range(2)
            ]
        )
        self.mamba_norm = RMSNorm(dim, eps=1e-5)
        self.mamba_drop_path = DropPath(0.2)

        # ── Output heads (DONUT-style) ───────────────────────────────────────
        self.joint_mlp = MLPLayer(dim, dim, dim)
        self.delta_head = MLPLayer(dim, dim, 2)      # residual pos correction
        self.scale_head = MLPLayer(dim, dim, 2)      # independent
        self.heading_head = MLPLayer(dim, dim, 1)    # residual heading correction
        self.conc_head = MLPLayer(dim, dim, 1)       # independent

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        proposer_features: torch.Tensor,
        proposed_pos: torch.Tensor,
        proposed_heading: torch.Tensor,
        intent_tokens: torch.Tensor,
        social_encoding: torch.Tensor,
        map_encoding: torch.Tensor,
        social_mask=None,
        map_mask=None,
    ):
        """Refine one segment's predictions.

        Args:
            proposer_features:  (B, K, L, C) feature output from proposer
            proposed_pos:       (B, K, L, 2) proposed absolute positions
            proposed_heading:   (B, K, L)    proposed headings
            intent_tokens:      (B, K, C)    current intent tokens
            social_encoding:    (B, N, C)    social context
            map_encoding:       (B, M, C)    map context
            social_mask:        (B, N) bool  True = ignore
            map_mask:           (B, M) bool  True = ignore

        Returns:
            refined_pos:      (B, K, L, 2)
            refined_scale:    (B, K, L, 2)
            refined_heading:  (B, K, L)
            refined_conc:     (B, K, L)
        """
        B, K, L, C = proposer_features.shape
        N = social_encoding.size(-2)
        M = map_encoding.size(-2)

        # ── Encode proposed trajectory (detached pos/head) ───────────────────
        prop_input = torch.cat([
            proposed_pos.detach(),                                  # (B, K, L, 2)
            proposed_heading.detach().unsqueeze(-1),                # (B, K, L, 1)
        ], dim=-1)                                                 # (B, K, L, 3)
        prop_feat = self.proposal_encoder(prop_input)              # (B, K, L, C)

        # ── Fuse with proposer features (gradient flows back to proposer) ────
        refiner_query = self.fuse_proj(
            torch.cat([proposer_features, prop_feat], dim=-1)       # (B, K, L, 2C)
        )                                                          # (B, K, L, C)

        # Flatten B×K for parallel processing
        refiner_query = refiner_query.reshape(B * K, L, C)         # (B*K, L, C)

        # ── 1) Map cross-attn ────────────────────────────────────────────────
        if map_encoding.dim() == 4:
            map_exp = map_encoding.reshape(B * K, M, C)
        else:
            map_exp = (
                map_encoding.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, M, C)
            )
        map_mask_exp = None
        if map_mask is not None:
            map_mask_exp = map_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, M)
        for blk in self.map_cross_attn:
            refiner_query = blk(
                refiner_query, map_exp, key_padding_mask=map_mask_exp
            )

        # ── 2) Social cross-attn ─────────────────────────────────────────────
        if social_encoding.dim() == 4:
            social_exp = social_encoding.reshape(B * K, N, C)
        else:
            social_exp = (
                social_encoding.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, N, C)
            )
        social_mask_exp = None
        if social_mask is not None:
            social_mask_exp = social_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, N)
        for blk in self.social_cross_attn:
            refiner_query = blk(
                refiner_query, social_exp, key_padding_mask=social_mask_exp
            )

        # ── 4) Intra-segment BiMamba ─────────────────────────────────────────
        residual = None
        for blk in self.segment_mamba:
            refiner_query, residual = blk(refiner_query, residual)

        fused_fn = rms_norm_fn if isinstance(self.mamba_norm, RMSNorm) else layer_norm_fn
        refiner_query = fused_fn(
            self.mamba_drop_path(refiner_query),
            self.mamba_norm.weight,
            self.mamba_norm.bias,
            eps=self.mamba_norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )                                                          # (B*K, L, C)

        # ── 3) Mode self-attn (IntentG-style) ────────────────────────────────
        refiner_mode = (
            refiner_query.reshape(B, K, L, C)
            .permute(0, 2, 1, 3)                                   # (B, L, K, C)
            .reshape(B * L, K, C)                                  # (B*L, K, C)
        )
        mode_id_r = self.mode_id_embed.weight.unsqueeze(0).expand(B * L, -1, -1)  # (B*L, K, C)
        refiner_mode = refiner_mode + mode_id_r
        for blk in self.mode_self_attn:
            refiner_mode = blk(refiner_mode)
        refiner_query = (
            refiner_mode.reshape(B, L, K, C)
            .permute(0, 2, 1, 3)                                   # (B, K, L, C)
            .reshape(B * K, L, C)                                  # (B*K, L, C)
        )

        refiner_bkl = refiner_query.reshape(B, K, L, C)            # (B, K, L, C)

        # ── Output heads ─────────────────────────────────────────────────────
        feat = self.joint_mlp(refiner_bkl)                         # (B, K, L, C)

        # Residual position correction on detached proposal
        delta_corr = self.delta_head(feat)                         # (B, K, L, 2)
        refined_pos = proposed_pos.detach() + delta_corr

        # Independent scale (DONUT refiner style: no cumsum, per-timestep)
        scale_raw = self.scale_head(feat)                          # (B, K, L, 2)
        refined_scale = F.elu(scale_raw, alpha=1.0) + 1.0 + 1e-4   # (B, K, L, 2)

        # Residual heading correction on detached proposal
        heading_corr = self.heading_head(feat).squeeze(-1)         # (B, K, L)
        refined_heading = proposed_heading.detach() + heading_corr

        # Independent concentration
        conc_raw = self.conc_head(feat).squeeze(-1)                # (B, K, L)
        refined_conc = 1.0 / (0.02 + F.elu(conc_raw) + 1.0)      # (B, K, L)

        return (
            refined_pos,
            refined_scale,
            refined_heading,
            refined_conc,
        )
