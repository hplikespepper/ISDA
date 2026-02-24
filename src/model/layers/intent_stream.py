"""
Intent Stream for ISDA.

Maintains a slowly-evolving set of K intent tokens.
Each segment performs a coarse-to-fine refinement:
  - Segments 0-1: global scene cross-attn (large receptive field)
  - Segments 2-3: nearby lane cross-attn (medium receptive field)
  - Segments 4-5: local map cross-attn  (small receptive field)

After motion decoding, a gated residual update from the motion stream
feeds back into the intent tokens (motion → intent, with restricted amplitude).
"""

import torch
import torch.nn as nn
from .transformer_blocks import Cross_Block, Block


class IntentStream(nn.Module):
    """Coarse-to-fine intent stream with gated updates."""

    def __init__(
        self,
        dim: int = 128,
        num_modes: int = 6,
        intent_coarse_to_fine: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modes = num_modes
        self.intent_coarse_to_fine = intent_coarse_to_fine

        # ── Initialisation ──────────────────────────────────────────────────
        # Base intent token comes from focal-agent encoding
        self.intent_init = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        # Per-mode learnable offset (K distinct "personalities")
        self.multi_modal_query_embedding = nn.Embedding(num_modes, dim)
        self.register_buffer("modal", torch.arange(num_modes).long())

        # ── Intent refinement ───────────────────────────────────────────────
        # Default: one shared 2-layer cross-attn stack for all segments.
        # Optional: coarse-to-fine with 3 separate stacks (global/local/fine).
        if intent_coarse_to_fine:
            # Segments 0-1: global
            self.intent_global_refine = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )
            # Segments 2-3: medium / nearby lanes
            self.intent_local_refine = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )
            # Segments 4-5: fine / local map
            self.intent_fine_refine = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )
        else:
            self.intent_refine = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(2)]
            )

        # ── Intent self-attention (IntentG-style) ─────────────────────────
        # Apply self-attn on K intent tokens after context cross-attn,
        # to explicitly model inter-intent interaction/disentanglement.
        self.intent_self_refine = nn.ModuleList(
            [Block(dim=dim) for _ in range(2)]
        )
        # Per-mode identity embedding for self-attn anchor (Fix 3)
        self.mode_id_embed_self = nn.Embedding(num_modes, dim)

        # ── Motion cross-attention for intent (Fix 5) ────────────────────────
        # Motion features directly attend to intent (not just gate)
        # so intent can read what each mode actually predicted.
        self.motion_cross_attn = Cross_Block(dim=dim)

        # ── Motion → intent gated feedback ──────────────────────────────────
        # Reads motion last-step feature to compute intent update
        self.motion_feedback_proj = nn.Linear(dim, dim)
        # Gate: sigmoid output limits how much intent is updated each segment
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

    # ────────────────────────────────────────────────────────────────────────
    def init_intent_tokens(self, encoding: torch.Tensor) -> torch.Tensor:
        """Initialise intent tokens from scene encoding.

        Args:
            encoding: (B, N+M, C) full scene encoding; uses focal token [0].
        Returns:
            intent_tokens: (B, K, C)
        """
        B = encoding.size(0)
        focal_feat = encoding[:, 0]                               # (B, C)
        base = self.intent_init(focal_feat)                       # (B, C)
        modal = self.multi_modal_query_embedding(self.modal)      # (K, C)
        intent_tokens = base.unsqueeze(1) + modal.unsqueeze(0)    # (B, K, C)
        return intent_tokens

    # ────────────────────────────────────────────────────────────────────────
    def freeze_update_path(self) -> None:
        """Freeze parameters used only by per-segment intent refinement.

        This is for the `intent_update=False` mode where refine() is skipped
        during forward. Keeping these params trainable would trigger DDP
        unused-parameter errors when find_unused_parameters is disabled.
        """
        update_modules = [
            self.intent_self_refine,
            self.mode_id_embed_self,
            self.motion_cross_attn,
            self.motion_feedback_proj,
            self.gate,
        ]
        if self.intent_coarse_to_fine:
            update_modules.extend([
                self.intent_global_refine,
                self.intent_local_refine,
                self.intent_fine_refine,
            ])
        else:
            update_modules.append(self.intent_refine)

        for module in update_modules:
            for param in module.parameters():
                param.requires_grad = False

    # ────────────────────────────────────────────────────────────────────────
    def refine(
        self,
        intent_tokens: torch.Tensor,
        context: torch.Tensor,
        motion_last: torch.Tensor,
        seg_idx: int,
        context_mask=None,
        detach_motion_input: bool = False,
    ) -> torch.Tensor:
        """Coarse-to-fine intent refinement with motion feedback.

        Args:
            intent_tokens: (B, K, C)  current intent state
            context:       (B, L, C)  map/scene context for this segment
            motion_last:   (B, K, C)  last-step motion query output (for feedback)
            seg_idx:       int        current segment index in [0, 5]
            context_mask:  (B, L) bool key-padding mask (True = ignore), optional
        Returns:
            intent_tokens: (B, K, C)  updated intent tokens
        """
        B, K, C = intent_tokens.shape
        L = context.size(1)

        # ── Select refinement blocks ───────────────────────────────────────
        if self.intent_coarse_to_fine:
            if seg_idx < 2:
                refine_blocks = self.intent_global_refine
            elif seg_idx < 4:
                refine_blocks = self.intent_local_refine
            else:
                refine_blocks = self.intent_fine_refine
        else:
            refine_blocks = self.intent_refine

        # Expand: treat B×K as batch for cross-attn
        # intent_flat:      (B*K, 1, C)
        # context_expanded: (B*K, L, C)
        intent_flat = intent_tokens.reshape(B * K, 1, C)
        context_expanded = (
            context.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, L, C)
        )
        if context_mask is not None:
            # context_mask: (B, L) → (B*K, L)
            mask_expanded = (
                context_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, L)
            )
        else:
            mask_expanded = None

        intent_updated = intent_flat
        for blk in refine_blocks:
            intent_updated = blk(
                intent_updated, context_expanded, key_padding_mask=mask_expanded
            )                                                      # (B*K, 1, C)
        intent_updated = intent_updated.reshape(B, K, C)           # (B, K, C)

        # ── Motion cross-attn: intent reads motion features (Fix 5) ──────
        # Detach motion to avoid intent gradients affecting motion branch
        motion_input = motion_last.detach() if detach_motion_input else motion_last
        motion_proj = self.motion_feedback_proj(motion_input)        # (B, K, C)
        # Each intent token (Q) attends to all K motion features (KV)
        intent_updated = self.motion_cross_attn(
            intent_updated, motion_proj
        )                                                          # (B, K, C)

        # ── Intent self-attn across modes (K) + mode_id anchor (Fix 3) ──
        mode_id = self.mode_id_embed_self.weight.unsqueeze(0).expand(B, -1, -1)  # (B, K, C)
        intent_updated = intent_updated + mode_id
        for blk in self.intent_self_refine:
            intent_updated = blk(intent_updated)                    # (B, K, C)

        # ── Gated residual update ────────────────────────────────────────────
        gate_input = torch.cat([intent_tokens, motion_proj], dim=-1)  # (B, K, 2C)
        gate_val = self.gate(gate_input)                             # (B, K, C) ∈ (0,1)

        # Final intent = old + gate * (refined - old)
        intent_tokens = intent_tokens + gate_val * (intent_updated - intent_tokens)

        return intent_tokens

    # ────────────────────────────────────────────────────────────────────────
    def forward(self, encoding: torch.Tensor) -> torch.Tensor:
        """Shortcut: just initialise tokens (used at model startup)."""
        return self.init_intent_tokens(encoding)
