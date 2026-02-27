"""
Proposer for ISDA (plan_revised §1.4).

Takes coupled query (B, K, L, C) = intent[:,:,None,:] + state[:,None,:,:]
and produces per-segment predictions via DeMo-aligned Hybrid Coupling:
  1. Joint scene cross-attention on (B, K*L, C) — 3 layers
  2. Joint spatiotemporal self-attention on (B, K*L, C) — 3 layers
  3. Inter-mode self-attention on (B*L, K, C) — 3 layers
  4. Intra-segment BiMamba on (B*K, L, C) — 2 layers
  5. Output heads: seg_pos, seg_scale, seg_heading, seg_conc

Also includes physics extraction for L_phys.

Structure matches DeMo's TimeDecoder Hybrid Coupling Module:
  cross_block_dense  (3) → self_block_dense (3) →
  self_block_different_mode (3) → dense_embed_mamba (2 BiMamba)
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


class Proposer(nn.Module):
    """Proposer: DeMo-aligned hybrid coupling decoder for per-segment predictions.

    Matches DeMo's Hybrid Coupling Module structure:
      cross_block_dense (3 Cross_Block) on joint (B, K*L, C)
      self_block_dense  (3 Block)       on joint (B, K*L, C)
      self_block_different_mode (3 Block) on (B*L, K, C)
      dense_embed_mamba (2 BiMamba)       on (B*K, L, C)
    """

    def __init__(
        self,
        dim: int = 128,
        num_modes: int = 6,
        segment_len: int = 10,
        return_refiner_features: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modes = num_modes
        self.segment_len = segment_len
        self.return_refiner_features = return_refiner_features

        # ── 1) Map cross-attention (per-mode, 2 layers) ─────────────────────
        self.map_cross_attn = nn.ModuleList(
            [Cross_Block(dim=dim) for _ in range(2)]
        )

        # ── 2) Social cross-attention (per-mode, 2 layers) ──────────────────
        self.social_cross_attn = nn.ModuleList(
            [Cross_Block(dim=dim) for _ in range(2)]
        )

        # # ── 2) Joint spatiotemporal self-attention (DeMo: self_block_dense, 3 layers)
        # # All modes × timesteps self-attend on (B, K*L, C)
        # self.joint_self_attn = nn.ModuleList(
        #     [Block(dim=dim) for _ in range(3)]
        # )

        # ── 3) Inter-mode self-attention (DeMo: self_block_different_mode, 3 layers)
        # Per-timestep mode interaction on (B*L, K, C)
        self.mode_self_attn = nn.ModuleList(
            [Block(dim=dim) for _ in range(3)]
        )

        # ── 4) Intra-segment BiMamba (DeMo: dense_embed_mamba, 2 BiMamba layers)
        # Per-mode temporal processing on (B*K, L, C)
        self.segment_mamba = nn.ModuleList(
            [
                create_block(
                    d_model=dim,
                    layer_idx=i,
                    drop_path=0.2,
                    bimamba=True,
                    rms_norm=True,
                )
                for i in range(2)
            ]
        )
        self.mamba_norm = RMSNorm(dim, eps=1e-5)
        self.mamba_drop_path = DropPath(0.2)

        # ── Output heads (DONUT-style MLPLayer) ──────────────────────────────
        self.joint_mlp = MLPLayer(dim, dim, dim)
        self.delta_head = MLPLayer(dim, dim, 2)        # position delta
        self.scale_head = MLPLayer(dim, dim, 2)        # Laplace scale
        self.heading_head = MLPLayer(dim, dim, 1)      # heading
        self.conc_head = MLPLayer(dim, dim, 1)         # Von-Mises concentration
        if self.return_refiner_features:
            self.feats_head = MLPLayer(dim, dim, dim)  # features for refiner

        # ── Physics heads (supervision-only, for L_phys) ─────────────────────
        self.velocity_head = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.accel_head = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        coupled_query: torch.Tensor,
        social_encoding: torch.Tensor,
        map_encoding: torch.Tensor,
        last_pos: torch.Tensor,
        social_mask: torch.Tensor = None,
        map_mask: torch.Tensor = None,
    ):
        """Decode one segment from the coupled query (DeMo-aligned).

        Processing order matches DeMo's Hybrid Coupling Module:
          1. Joint scene cross-attn on (B, K*L, C)
          2. Joint spatiotemporal self-attn on (B, K*L, C)
          3. Inter-mode self-attn on (B*L, K, C)
          4. BiMamba temporal on (B*K, L, C)

        Args:
            coupled_query:   (B, K, L, C) = intent + state broadcast
            social_encoding: (B, N, C)
            map_encoding:    (B, M, C)
            last_pos:        (B, K, 2) start position for cumsum
            social_mask:     (B, N) bool True=ignore
            map_mask:        (B, M) bool True=ignore

        Returns:
            seg_pos:            (B, K, L, 2)
            seg_scale:          (B, K, L, 2)
            seg_heading:        (B, K, L)
            seg_conc:           (B, K, L)
            motion_last:        (B, K, C)  last-step feature (for pi aggregation)
            scale_end:          (B, K, 2)
            proposer_features:  (B, K, L, C) or None
            velocity:           (B, K, 2) for L_phys
            accel:              (B, K, 2) for L_phys
        """
        B, K, L, C = coupled_query.shape
        N = social_encoding.size(-2)
        M = map_encoding.size(-2)

        # ── 1) Map cross-attn (per-mode, B*K, L, C) ─────────────────────────
        query = coupled_query.reshape(B * K, L, C)
        if map_encoding.dim() == 4:
            map_expanded = map_encoding.reshape(B * K, M, C)
        else:
            map_expanded = (
                map_encoding.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, M, C)
            )
        map_mask_exp = None
        if map_mask is not None:
            map_mask_exp = map_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, M)
        for blk in self.map_cross_attn:
            query = blk(query, map_expanded, key_padding_mask=map_mask_exp)

        # ── 2) Social cross-attn (per-mode, B*K, L, C) ──────────────────────
        if social_encoding.dim() == 4:
            social_expanded = social_encoding.reshape(B * K, N, C)
        else:
            social_expanded = (
                social_encoding.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, N, C)
            )
        social_mask_exp = None
        if social_mask is not None:
            social_mask_exp = social_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, N)
        for blk in self.social_cross_attn:
            query = blk(query, social_expanded, key_padding_mask=social_mask_exp)

        query = query.reshape(B, K, L, C)  # (B, K, L, C)

        # ── 3) Inter-mode self-attn on (B*L, K, C) ──────────────────────────
        # DeMo: self_block_different_mode — per-timestep mode interaction
        query_mode = (
            query.permute(0, 2, 1, 3)  # (B, L, K, C)
            .reshape(B * L, K, C)
        )
        for blk in self.mode_self_attn:
            query_mode = blk(query_mode)
        query = (
            query_mode.reshape(B, L, K, C)
            .permute(0, 2, 1, 3)  # (B, K, L, C)
        )

        # ── 4) BiMamba temporal on (B*K, L, C) ──────────────────────────────
        # DeMo: dense_embed_mamba — per-mode temporal processing
        query_mamba = query.reshape(B * K, L, C)
        residual = None
        for blk in self.segment_mamba:
            query_mamba, residual = blk(query_mamba, residual)

        fused_fn = rms_norm_fn if isinstance(self.mamba_norm, RMSNorm) else layer_norm_fn
        query_mamba = fused_fn(
            self.mamba_drop_path(query_mamba),
            self.mamba_norm.weight,
            self.mamba_norm.bias,
            eps=self.mamba_norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )  # (B*K, L, C)

        query_bkl = query_mamba.reshape(B, K, L, C)  # (B, K, L, C)

        # ── Output heads ─────────────────────────────────────────────────────
        feat = self.joint_mlp(query_bkl)  # (B, K, L, C)
        proposer_features = self.feats_head(feat) if self.return_refiner_features else None

        seg_delta = self.delta_head(feat)  # (B, K, L, 2)

        seg_scale_raw = self.scale_head(feat)  # (B, K, L, 2)
        seg_scale = F.elu(seg_scale_raw, alpha=1.0) + 1.0 + 1e-4

        scale_end = seg_scale[:, :, -1]  # (B, K, 2)

        seg_heading = self.heading_head(feat).squeeze(-1)  # (B, K, L)
        seg_conc_raw = self.conc_head(feat).squeeze(-1)
        seg_conc = 1.0 / (0.02 + F.elu(seg_conc_raw) + 1.0)

        # Absolute positions via cumsum
        seg_pos = last_pos.unsqueeze(2) + torch.cumsum(seg_delta, dim=2)  # (B,K,L,2)

        # Motion last for pi computation + physics
        motion_last = query_bkl[:, :, -1]  # (B, K, C)

        # Physics heads (supervision-only)
        velocity = self.velocity_head(motion_last)  # (B, K, 2)
        accel = self.accel_head(motion_last)  # (B, K, 2)

        return (
            seg_pos,
            seg_scale,
            seg_heading,
            seg_conc,
            motion_last,
            scale_end,
            proposer_features,
            velocity,
            accel,
        )
