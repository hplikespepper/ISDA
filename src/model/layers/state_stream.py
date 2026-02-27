"""
State Stream for ISDA (plan_revised §1).

Maintains a time-dimension state token (B, L, C) where L=10.
  - Initialised via temporal_expand_mlp(concat(carry, time_scalar))
  - Independent processing: map cross-attn + social cross-attn + intra-segment BiMamba
  - Auxiliary output: 1 dense trajectory per segment (l_dense supervision)
  - Carry: Mamba output last step → next segment carry

Both streams interact with the full scene context (map + social), matching DeMo's
design where all query types attend to the complete scene encoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_blocks import Cross_Block

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from .mamba.vim_mamba import create_block
from timm.models.layers import DropPath


class StateStream(nn.Module):
    """Time-dimension state stream with temporal expansion and BiMamba."""

    SEGMENT_LEN = 10
    NUM_SEGMENTS = 6
    FUTURE_STEPS = 60  # NUM_SEGMENTS * SEGMENT_LEN

    def __init__(self, dim: int = 128, scene_context: str = "split") -> None:
        super().__init__()
        self.dim = dim
        self.scene_context = scene_context

        assert scene_context in ("split", "concat"), (
            f"Invalid scene_context='{scene_context}'. Choose 'split' or 'concat'."
        )

        # ── Initialisation: focal agent token → carry ────────────────────────
        self.carry_init = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

        # ── Temporal expansion MLP: concat(carry, time_scalar) → state step ──
        # carry (C) + time_scalar (1) → C
        self.temporal_expand_mlp = nn.Sequential(
            nn.Linear(dim + 1, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # ── Pre-compute absolute time scalars for 60 steps ───────────────────
        # time_scalars[i] = (i + 1) * 0.1  for i in 0..59
        time_scalars = torch.arange(1, self.FUTURE_STEPS + 1).float() * 0.1  # (60,)
        self.register_buffer("time_scalars", time_scalars)

        if self.scene_context == "split":
            # ── Separate map + social cross-attention ────────────────────────
            self.map_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )
            self.social_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )
        else:  # "concat"
            # ── Single scene cross-attention (DeMo-style) ───────────────────
            self.scene_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )

        # ── Intra-segment BiMamba ────────────────────────────────────────────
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

        # ── Auxiliary dense trajectory head (l_dense supervision) ────────────
        # DeMo-style deeper MLP: C → 256 → LN → C → 64 → 2
        self.dense_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, dim),
            nn.GELU(),
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    # ────────────────────────────────────────────────────────────────────────
    def init_carry(self, encoding: torch.Tensor) -> torch.Tensor:
        """Initialise carry from focal agent feature.

        Args:
            encoding: (B, N+M, C) full scene encoding; uses focal token [0].
        Returns:
            carry: (B, C)
        """
        focal_feat = encoding[:, 0]  # (B, C)
        return self.carry_init(focal_feat)  # (B, C)

    # ────────────────────────────────────────────────────────────────────────
    def expand_state_tokens(
        self,
        carry: torch.Tensor,
        seg_idx: int,
    ) -> torch.Tensor:
        """Expand carry into L state tokens using temporal_expand_mlp.

        Args:
            carry:   (B, C) carry-over state from previous segment
            seg_idx: int    current segment index in [0, 5]
        Returns:
            state_tokens: (B, L, C)
        """
        B, C = carry.shape
        L = self.SEGMENT_LEN
        device = carry.device

        state_tokens = []
        for t in range(L):
            abs_time = self.time_scalars[seg_idx * L + t]  # scalar
            time_val = abs_time.expand(B, 1)  # (B, 1)
            inp = torch.cat([carry, time_val], dim=-1)  # (B, C+1)
            state_tokens.append(self.temporal_expand_mlp(inp))  # (B, C)

        state_tokens = torch.stack(state_tokens, dim=1)  # (B, L, C)
        return state_tokens

    # ────────────────────────────────────────────────────────────────────────
    def process(
        self,
        state_tokens: torch.Tensor,
        map_encoding: torch.Tensor,
        social_encoding: torch.Tensor,
        map_mask: torch.Tensor = None,
        social_mask: torch.Tensor = None,
    ):
        """Independent state processing: map cross-attn + social cross-attn + BiMamba.

        Args:
            state_tokens:    (B, L, C)
            map_encoding:    (B, M, C) map context
            social_encoding: (B, N, C) social context
            map_mask:        (B, M) bool True=ignore
            social_mask:     (B, N) bool True=ignore
        Returns:
            state_processed: (B, L, C) processed state
            carry_next:      (B, C) last-step state for next segment carry
            dense_pred_seg:  (B, L, 2) auxiliary dense trajectory for this segment
        """
        B, L, C = state_tokens.shape

        # ── 1) Scene cross-attention ─────────────────────────────────────────
        if self.scene_context == "split":
            # --- Map cross-attn: state Q × map KV ---
            for blk in self.map_cross_attn:
                state_tokens = blk(
                    state_tokens, map_encoding, key_padding_mask=map_mask
                )  # (B, L, C)

            # --- Social cross-attn: state Q × social KV ---
            for blk in self.social_cross_attn:
                state_tokens = blk(
                    state_tokens, social_encoding, key_padding_mask=social_mask
                )  # (B, L, C)
        else:  # "concat" — DeMo-style single scene cross-attn
            scene_ctx = torch.cat([map_encoding, social_encoding], dim=1)  # (B, M+N, C)
            scene_mask = None
            if map_mask is not None or social_mask is not None:
                _map_mask = map_mask if map_mask is not None else torch.zeros(B, map_encoding.size(1), dtype=torch.bool, device=state_tokens.device)
                _social_mask = social_mask if social_mask is not None else torch.zeros(B, social_encoding.size(1), dtype=torch.bool, device=state_tokens.device)
                scene_mask = torch.cat([_map_mask, _social_mask], dim=1)
            for blk in self.scene_cross_attn:
                state_tokens = blk(
                    state_tokens, scene_ctx, key_padding_mask=scene_mask
                )  # (B, L, C)

        # ── 2) Intra-segment BiMamba ─────────────────────────────────────────
        residual = None
        mamba_input = state_tokens  # (B, L, C)
        for blk in self.segment_mamba:
            mamba_input, residual = blk(mamba_input, residual)

        fused_fn = rms_norm_fn if isinstance(self.mamba_norm, RMSNorm) else layer_norm_fn
        state_processed = fused_fn(
            self.mamba_drop_path(mamba_input),
            self.mamba_norm.weight,
            self.mamba_norm.bias,
            eps=self.mamba_norm.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )  # (B, L, C)

        # ── Carry for next segment: last-step state ──────────────────────────
        carry_next = state_processed[:, -1, :]  # (B, C)

        # ── Auxiliary dense prediction ───────────────────────────────────────
        dense_pred_seg = self.dense_head(state_processed)  # (B, L, 2)

        return state_processed, carry_next, dense_pred_seg
