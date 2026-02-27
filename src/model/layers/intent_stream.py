"""
Intent Stream for ISDA (plan_revised §1).

Maintains K intent tokens (B, K, C) modelling spatial intent ("where to go").

Per-segment independent processing:
  1. Map cross-attn: intent Q × map KV — lane structure guides spatial intent
  2. Social cross-attn: intent Q × social KV — surrounding agent behaviour informs intent
  3. Mode self-attn: K modes interact, maintaining diversity
  4. Auxiliary output: decode K coarse trajectories (best-of-K auxiliary supervision)
  5. Output becomes the new intent_tokens (direct update, no gate)

Both streams interact with the full scene context (map + social), matching DeMo's
design where all query types attend to the complete scene encoding.

Intent and State are orthogonal: Intent differentiates on K dimension (modes),
State differentiates on L dimension (time steps).
"""

import torch
import torch.nn as nn
from .transformer_blocks import Cross_Block, Block


class IntentStream(nn.Module):
    """Intent stream with scene cross-attn, mode self-attn, and coarse aux output."""

    def __init__(
        self,
        dim: int = 128,
        num_modes: int = 6,
        num_segments: int = 6,
        segment_len: int = 10,
        scene_context: str = "split",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modes = num_modes
        self.num_segments = num_segments
        self.segment_len = segment_len
        self.scene_context = scene_context

        assert scene_context in ("split", "concat"), (
            f"Invalid scene_context='{scene_context}'. Choose 'split' or 'concat'."
        )

        # ── Initialisation ──────────────────────────────────────────────────
        self.intent_init = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        # Per-mode learnable offset (K distinct "personalities")
        self.multi_modal_query_embedding = nn.Embedding(num_modes, dim)
        self.register_buffer("modal", torch.arange(num_modes).long())

        if self.scene_context == "split":
            # ── Separate map + social cross-attention ────────────────────────
            self.map_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(3)]
            )
            self.social_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(3)]
            )
        else:  # "concat"
            # ── Single scene cross-attention (DeMo-style) ───────────────────
            self.scene_cross_attn = nn.ModuleList(
                [Cross_Block(dim=dim) for _ in range(3)]
            )

        # ── Mode self-attention (K modes interact) ──────────────────────────
        self.mode_self_attn = nn.ModuleList(
            [Block(dim=dim) for _ in range(3)]
        )

        # ── Auxiliary coarse trajectory head (l_intent_aux) ─────────────────
        # Predicts raw per-segment displacements (B, K, L, 2) from intent features.
        # Loss function converts to absolute positions using GT segment starts,
        # decoupled from proposer's position accumulation (no cascade error).
        self.coarse_traj_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Linear(256, segment_len * 2),
        )
        # Coarse probability head
        self.coarse_prob_head = nn.Sequential(
            nn.Linear(dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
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
        focal_feat = encoding[:, 0]  # (B, C)
        base = self.intent_init(focal_feat)  # (B, C)
        modal = self.multi_modal_query_embedding(self.modal)  # (K, C)
        intent_tokens = base.unsqueeze(1) + modal.unsqueeze(0)  # (B, K, C)
        return intent_tokens

    # ────────────────────────────────────────────────────────────────────────
    def process(
        self,
        intent_tokens: torch.Tensor,
        map_encoding: torch.Tensor,
        social_encoding: torch.Tensor,
        map_mask: torch.Tensor = None,
        social_mask: torch.Tensor = None,
        seg_idx: int = 0,
    ):
        """Independent intent processing for one segment.

        Args:
            intent_tokens:   (B, K, C)
            map_encoding:    (B, M, C)
            social_encoding: (B, N, C) social context
            map_mask:        (B, M) bool True=ignore
            social_mask:     (B, N) bool True=ignore
            seg_idx:         int current segment index
        Returns:
            intent_updated: (B, K, C)  new intent tokens (direct replacement)
            coarse_disp:    (B, K, L, 2) raw displacements (loss adds GT starts)
            coarse_probs:   (B, K)     auxiliary mode probabilities (logits)
        """
        B, K, C = intent_tokens.shape
        L = self.segment_len

        # ── 1) Scene cross-attention ─────────────────────────────────────────
        intent_flat = intent_tokens.reshape(B * K, 1, C)

        if self.scene_context == "split":
            # --- Map cross-attn: intent Q × map KV ---
            M = map_encoding.size(-2)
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
                intent_flat = blk(
                    intent_flat, map_expanded, key_padding_mask=map_mask_exp
                )

            # --- Social cross-attn: intent Q × social KV ---
            N = social_encoding.size(-2)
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
                intent_flat = blk(
                    intent_flat, social_expanded, key_padding_mask=social_mask_exp
                )
        else:  # "concat" — DeMo-style single scene cross-attn
            scene_ctx = torch.cat([map_encoding, social_encoding], dim=1)  # (B, M+N, C)
            scene_ctx_exp = (
                scene_ctx.unsqueeze(1).expand(-1, K, -1, -1)
                .reshape(B * K, scene_ctx.size(1), C)
            )
            scene_mask_exp = None
            if map_mask is not None or social_mask is not None:
                _map_mask = map_mask if map_mask is not None else torch.zeros(B, map_encoding.size(1), dtype=torch.bool, device=intent_tokens.device)
                _social_mask = social_mask if social_mask is not None else torch.zeros(B, social_encoding.size(1), dtype=torch.bool, device=intent_tokens.device)
                scene_mask = torch.cat([_map_mask, _social_mask], dim=1)
                scene_mask_exp = scene_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
            for blk in self.scene_cross_attn:
                intent_flat = blk(
                    intent_flat, scene_ctx_exp, key_padding_mask=scene_mask_exp
                )

        intent_updated = intent_flat.reshape(B, K, C)  # (B, K, C)

        # ── 2) Mode self-attn (K modes interact) ────────────────────────────
        intent_sa_input = intent_updated
        for blk in self.mode_self_attn:
            intent_sa_input = blk(intent_sa_input)
        intent_updated = intent_sa_input  # (B, K, C) — direct update

        # ── 3) Auxiliary coarse trajectory output ────────────────────────────
        # Raw displacements — loss function adds GT segment starts to decouple
        # from proposer's position accumulation errors.
        coarse_disp = self.coarse_traj_head(intent_updated)  # (B, K, L*2)
        coarse_disp = coarse_disp.reshape(B, K, L, 2)  # (B, K, L, 2)

        coarse_probs = self.coarse_prob_head(intent_updated).squeeze(-1)  # (B, K)

        return intent_updated, coarse_disp, coarse_probs
