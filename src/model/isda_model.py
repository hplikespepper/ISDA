"""
ISDA v2: Intent-State Decoupled Autoregressive Prediction (plan_revised).

Core idea: DeMo-style Intent/State dual-stream decoupling adapted to ISDA's
AR segmented framework, forming "dual-stream persistent + intra-segment
coupled prediction" architecture.

Model structure:
  ┌─── Scene Encoder (from DeMo, unchanged) ─────────────────────────────┐
  │  Agent Mamba + Lane MLP + Type/Pos embed + Scene Transformer          │
  └──────────────────────────────────────────────────────────────────────┘
              ↓ encoding (B, N+M, C)
  ┌─── ISDA v2 Dual-Stream Decoder ─────────────────────────────────────┐
  │  For each segment seg_idx = 0..5:                                     │
  │  ┌─ Independent Stream Processing ──────────────────────────────────┐ │
  │  │  Intent (B,K,C): map cross-attn + mode self-attn → coarse traj  │ │
  │  │  State  (B,L,C): social cross-attn + BiMamba → dense traj       │ │
  │  └──────────────────────────────────────────────────────────────────┘ │
  │  ┌─ Coupling + Proposer ────────────────────────────────────────────┐ │
  │  │  coupled = intent[:,:,None] + state[:,None,:] → (B,K,L,C)       │ │
  │  │  Proposer: map/social cross-attn → Mamba → mode self-attn       │ │
  │  │  → output heads → seg_pos, seg_scale, seg_heading, seg_conc     │ │
  │  └──────────────────────────────────────────────────────────────────┘ │
  │  ┌─ Refiner (optional) ────────────────────────────────────────────┐  │
  │  │  Residual refinement of proposer output                         │  │
  │  └──────────────────────────────────────────────────────────────────┘ │
  │  ┌─ Segment Update ────────────────────────────────────────────────┐  │
  │  │  State carry = state_processed[:,-1] → temporal_expand_mlp      │  │
  │  │  Intent already updated in independent processing               │  │
  │  │  Social: H_id + PE(rel_pos) rebuild                             │  │
  │  │  Map: query-side PE(focal_pos) update only                      │  │
  │  └──────────────────────────────────────────────────────────────────┘ │
  └──────────────────────────────────────────────────────────────────────┘
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.lane_embedding import LaneEmbeddingLayer
from .layers.transformer_blocks import Block
from .layers.mamba.vim_mamba import create_block
from .layers.intent_stream import IntentStream
from .layers.state_stream import StateStream
from .layers.proposer import Proposer
from .layers.context_update import ContextUpdateV2
from .layers.motion_stream import MotionRefiner

from timm.models.layers import DropPath
try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


class ISDAModel(nn.Module):
    """ISDA v2: Dual-Stream Decoupled AR Trajectory Predictor."""

    NUM_SEGMENTS = 6
    SEGMENT_LEN = 10
    FUTURE_STEPS = 60  # = NUM_SEGMENTS * SEGMENT_LEN

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop_path: float = 0.2,
        future_steps: int = 60,
        num_modes: int = 6,
        use_heading: bool = True,
        use_refiner: bool = True,
        scene_context: str = "split",
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.num_modes = num_modes
        self.scene_context = scene_context
        self.use_heading = use_heading
        self.use_refiner = use_refiner

        # ════════════════════════════════════════════════════════════════════
        # Scene Encoder (identical to DeMo / ISDA v1)
        # ════════════════════════════════════════════════════════════════════
        self.hist_embed_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )
        self.hist_embed_mamba = nn.ModuleList(
            [
                create_block(
                    d_model=embed_dim,
                    layer_idx=i,
                    drop_path=drop_path,
                    bimamba=False,
                    rms_norm=True,
                )
                for i in range(4)
            ]
        )
        self.norm_f = RMSNorm(embed_dim, eps=1e-5)
        self.drop_path_enc = DropPath(drop_path)

        self.lane_embed = LaneEmbeddingLayer(3, embed_dim)

        self.pos_embed = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.blocks = nn.ModuleList(
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=drop_path,
            )
            for _ in range(5)
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.actor_type_embed = nn.Parameter(torch.Tensor(4, embed_dim))
        self.lane_type_embed = nn.Parameter(torch.Tensor(3, embed_dim))

        # ════════════════════════════════════════════════════════════════════
        # ISDA v2 Decoder Modules
        # ════════════════════════════════════════════════════════════════════

        # Intent stream (K modes, spatial intent)
        self.intent_stream = IntentStream(
            dim=embed_dim,
            num_modes=num_modes,
            num_segments=self.NUM_SEGMENTS,
            segment_len=self.SEGMENT_LEN,
            scene_context=scene_context,
        )

        # State stream (L=10 time steps, temporal dynamics)
        self.state_stream = StateStream(dim=embed_dim, scene_context=scene_context)

        # Proposer (coupled query → segment predictions)
        self.proposer = Proposer(
            dim=embed_dim,
            num_modes=num_modes,
            segment_len=self.SEGMENT_LEN,
            return_refiner_features=use_refiner,
        )

        # Refiner (optional, DONUT-style residual correction)
        if self.use_refiner:
            self.motion_refiner = MotionRefiner(
                dim=embed_dim,
                num_modes=num_modes,
                segment_len=self.SEGMENT_LEN,
            )

        # Context update (feature reuse + dynamic position)
        self.context_update = ContextUpdateV2(dim=embed_dim)

        # ── Mode probability (pi) ────────────────────────────────────────────
        # DeMo-style: max-pool coupled features over segments, then MLP → pi
        self.pi_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        self._init_weights()

    # ────────────────────────────────────────────────────────────────────────
    def _init_weights(self) -> None:
        nn.init.normal_(self.actor_type_embed, std=0.02)
        nn.init.normal_(self.lane_type_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    # ────────────────────────────────────────────────────────────────────────
    def load_from_checkpoint(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        state_dict = {
            k[len("net."):]: v for k, v in ckpt.items() if k.startswith("net.")
        }
        return self.load_state_dict(state_dict=state_dict, strict=False)

    # ────────────────────────────────────────────────────────────────────────
    def _encode_scene(self, data: dict):
        """Encode agents + lanes into a shared scene representation.

        Returns:
            x_encoder:      (B, N+M, C)
            key_valid_mask: (B, N+M) bool
            N: number of agents
            M: number of lanes
        """
        hist_valid_mask = data["x_valid_mask"]
        hist_key_valid_mask = data["x_key_valid_mask"]
        hist_feat = torch.cat(
            [
                data["x_positions_diff"],
                data["x_velocity_diff"][..., None],
                hist_valid_mask[..., None],
            ],
            dim=-1,
        )

        B, N, L, D = hist_feat.shape
        hist_feat = hist_feat.view(B * N, L, D)
        hist_feat_key_valid = hist_key_valid_mask.view(B * N)

        actor_feat = self.hist_embed_mlp(
            hist_feat[hist_feat_key_valid].contiguous()
        )
        residual = None
        for blk in self.hist_embed_mamba:
            actor_feat, residual = blk(actor_feat, residual)
        fused_fn = (
            rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
        )
        actor_feat = fused_fn(
            self.drop_path_enc(actor_feat),
            self.norm_f.weight,
            self.norm_f.bias,
            eps=self.norm_f.eps,
            residual=residual,
            prenorm=False,
            residual_in_fp32=True,
        )
        actor_feat = actor_feat[:, -1]
        actor_feat_tmp = torch.zeros(
            B * N, actor_feat.shape[-1], device=actor_feat.device
        )
        actor_feat_tmp[hist_feat_key_valid] = actor_feat
        actor_feat = actor_feat_tmp.view(B, N, actor_feat.shape[-1])

        lane_valid_mask = data["lane_valid_mask"]
        lane_normalized = data["lane_positions"] - data["lane_centers"].unsqueeze(-2)
        lane_normalized = torch.cat(
            [lane_normalized, lane_valid_mask[..., None]], dim=-1
        )
        B, M, Ll, Dl = lane_normalized.shape
        lane_feat = self.lane_embed(lane_normalized.view(-1, Ll, Dl).contiguous())
        lane_feat = lane_feat.view(B, M, -1)

        x_centers = torch.cat([data["x_centers"], data["lane_centers"]], dim=1)
        angles = torch.cat(
            [data["x_angles"][:, :, -1], data["lane_angles"]], dim=1
        )
        x_angles = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        pos_feat = torch.cat([x_centers, x_angles], dim=-1)
        pos_embed = self.pos_embed(pos_feat)

        actor_type_embed = self.actor_type_embed[data["x_attr"][..., 2].long()]
        lane_type_embed = self.lane_type_embed[data["lane_attr"][..., 0].long()]
        actor_feat = actor_feat + actor_type_embed
        lane_feat = lane_feat + lane_type_embed

        x_encoder = torch.cat([actor_feat, lane_feat], dim=1)
        key_valid_mask = torch.cat(
            [data["x_key_valid_mask"], data["lane_key_valid_mask"]], dim=1
        )
        x_encoder = x_encoder + pos_embed

        for blk in self.blocks:
            x_encoder = blk(x_encoder, key_padding_mask=~key_valid_mask)
        x_encoder = self.norm(x_encoder)

        return x_encoder, key_valid_mask, N, M

    # ────────────────────────────────────────────────────────────────────────
    def _decode(
        self,
        x_encoder: torch.Tensor,
        key_valid_mask: torch.Tensor,
        N: int,
        M: int,
        data: dict,
        current_epoch: Optional[int] = None,
    ) -> dict:
        """ISDA v2 dual-stream AR decoding loop (plan_revised §4)."""
        B = x_encoder.size(0)
        K = self.num_modes
        S = self.NUM_SEGMENTS
        L = self.SEGMENT_LEN

        # ── Split social and map encodings ───────────────────────────────────
        social_encoding = x_encoder[:, :N]  # (B, N, C) — H_id (frozen identity)
        map_encoding = x_encoder[:, N:]     # (B, M, C) — fixed K/V for all segments

        social_mask = ~data["x_key_valid_mask"]  # (B, N) True=ignore
        map_mask = ~data["lane_key_valid_mask"]  # (B, M) True=ignore

        # ── Initialise intent tokens (B, K, C) ──────────────────────────────
        intent_tokens = self.intent_stream.init_intent_tokens(x_encoder)

        # ── Initialise state carry (B, C) ────────────────────────────────────
        state_carry = self.state_stream.init_carry(x_encoder)  # (B, C)

        # ── Focal agent initial position ─────────────────────────────────────
        last_pos = (
            data["x_positions"][:, 0, -1]
            .unsqueeze(1)
            .expand(-1, K, -1)
            .contiguous()
        )  # (B, K, 2)

        # ── Others initial positions ─────────────────────────────────────────
        others_current_pos = None
        if N > 1:
            others_current_pos = data["x_positions"][:, 1:N, -1]  # (B, N-1, 2)

        # ── AR loop collectors ───────────────────────────────────────────────
        traj_segs, scale_segs, heading_segs, conc_segs = [], [], [], []
        traj_segs_prop, scale_segs_prop = [], []
        heading_segs_prop, conc_segs_prop = [], []
        all_others_trajs = []
        phys_velocity, phys_accel = [], []
        motion_lasts = []

        # Dense auxiliary collectors (state stream)
        all_dense_segs = []
        # Coarse auxiliary collectors (intent stream)
        all_coarse_trajs = []
        all_coarse_probs = []

        last_scale_end: Optional[torch.Tensor] = None

        for seg_idx in range(S):
            # Focal position for context update: mean across modes for state stream, per-mode for intent/proposer
            focal_pos_mean = last_pos.mean(dim=1).detach()  # (B, 2)
            focal_pos_modes = last_pos.detach()             # (B, K, 2)

            # ── 1) Context update ─────────────────────────────────────────────
            lane_centers = data["lane_centers"]
            
            # Shared context update for state stream
            (
                map_query_pe_mean,
                social_tokens_mean,
                others_end_pos,
                others_traj,
            ) = self.context_update(
                map_encoding=map_encoding,
                h_id=social_encoding,
                lane_centers=lane_centers,
                focal_pos=focal_pos_mean,
                others_current_pos=others_current_pos if N > 1 else None,
            )
            
            # Per-mode context update for intent stream and proposer
            (
                map_query_pe_modes,
                social_tokens_modes,
                _,
                _,
            ) = self.context_update(
                map_encoding=map_encoding,
                h_id=social_encoding,
                lane_centers=lane_centers,
                focal_pos=focal_pos_modes,
                others_current_pos=others_current_pos if N > 1 else None,
            )

            if others_end_pos is not None:
                others_current_pos = others_end_pos
            if others_traj is not None:
                all_others_trajs.append(others_traj)

            # Map encoding with query-side PE for this segment
            map_enc_mean = map_encoding + map_query_pe_mean  # (B, M, C)
            map_enc_modes = map_encoding.unsqueeze(1) + map_query_pe_modes  # (B, K, M, C)

            # ── 2) Independent stream processing ──────────────────────────────

            # --- Intent stream: map + social cross-attn + mode self-attn → coarse disp
            intent_tokens, coarse_disp, coarse_probs = self.intent_stream.process(
                intent_tokens=intent_tokens,
                map_encoding=map_enc_modes,
                social_encoding=social_tokens_modes,
                map_mask=map_mask,
                social_mask=social_mask,
                seg_idx=seg_idx,
            )
            all_coarse_trajs.append(coarse_disp)   # (B, K, L, 2) raw displacements
            all_coarse_probs.append(coarse_probs)  # (B, K)

            # --- State stream: temporal expand → map + social cross-attn + BiMamba
            state_tokens = self.state_stream.expand_state_tokens(
                carry=state_carry, seg_idx=seg_idx
            )  # (B, L, C)
            state_processed, state_carry_next, dense_pred_seg = (
                self.state_stream.process(
                    state_tokens=state_tokens,
                    map_encoding=map_enc_mean,
                    social_encoding=social_tokens_mean,
                    map_mask=map_mask,
                    social_mask=social_mask,
                )
            )
            all_dense_segs.append(dense_pred_seg)  # (B, L, 2)

            # ── 3) Coupling: intent + state → (B, K, L, C) ──────────────────
            coupled_query = (
                intent_tokens.unsqueeze(2)     # (B, K, 1, C)
                + state_processed.unsqueeze(1) # (B, 1, L, C)
            )  # → (B, K, L, C)

            # ── 4) Proposer ───────────────────────────────────────────────────
            (
                seg_pos_prop,
                seg_scale_prop,
                seg_heading_prop,
                seg_conc_prop,
                motion_last,
                scale_end,
                proposer_features,
                velocity,
                accel,
            ) = self.proposer(
                coupled_query=coupled_query,
                social_encoding=social_tokens_modes,
                map_encoding=map_enc_modes,
                last_pos=last_pos,
                social_mask=social_mask,
                map_mask=map_mask,
            )

            last_scale_end = scale_end

            traj_segs_prop.append(seg_pos_prop)
            scale_segs_prop.append(seg_scale_prop)
            heading_segs_prop.append(seg_heading_prop)
            conc_segs_prop.append(seg_conc_prop)

            phys_velocity.append(velocity)
            phys_accel.append(accel)

            # ── 5) Refiner (optional) ─────────────────────────────────────────
            if self.use_refiner:
                (
                    seg_pos,
                    seg_scale,
                    seg_heading,
                    seg_conc,
                ) = self.motion_refiner(
                    proposer_features=proposer_features,
                    proposed_pos=seg_pos_prop,
                    proposed_heading=seg_heading_prop,
                    intent_tokens=intent_tokens,
                    social_encoding=social_tokens_modes,
                    map_encoding=map_enc_modes,
                    social_mask=social_mask,
                    map_mask=map_mask,
                )
            else:
                seg_pos = seg_pos_prop
                seg_scale = seg_scale_prop
                seg_heading = seg_heading_prop
                seg_conc = seg_conc_prop

            traj_segs.append(seg_pos)
            scale_segs.append(seg_scale)
            heading_segs.append(seg_heading)
            conc_segs.append(seg_conc)
            motion_lasts.append(motion_last)  # (B, K, C)

            # ── 6) Segment update ────────────────────────────────────────────
            # Position carry-over (stop-gradient)
            seg_end_pos = seg_pos[:, :, -1].detach()  # (B, K, 2)
            last_pos = seg_end_pos

            # State carry: Mamba last-step state → next segment
            state_carry = state_carry_next

            # Intent already updated in step 2 (direct update)

        # ── Assemble outputs ─────────────────────────────────────────────────
        y_hat = torch.cat(traj_segs, dim=2)           # (B, K, 60, 2)
        scal = torch.cat(scale_segs, dim=2)           # (B, K, 60, 2)
        heading_hat = torch.cat(heading_segs, dim=2)  # (B, K, 60)
        conc = torch.cat(conc_segs, dim=2)            # (B, K, 60)

        # Proposer outputs
        if self.use_refiner:
            y_hat_prop = torch.cat(traj_segs_prop, dim=2)
            scal_prop = torch.cat(scale_segs_prop, dim=2)
            heading_hat_prop = torch.cat(heading_segs_prop, dim=2)
            conc_prop = torch.cat(conc_segs_prop, dim=2)
        else:
            y_hat_prop = scal_prop = heading_hat_prop = conc_prop = None

        # ── Mode probability (pi) ───────────────────────────────────────────
        # DeMo-style: max-pool coupled features over segments, then MLP
        motion_all = torch.stack(motion_lasts, dim=2)  # (B, K, S, C)
        motion_pooled = motion_all.max(dim=2)[0]       # (B, K, C)
        pi_logit = self.pi_head(motion_pooled).squeeze(-1)  # (B, K)

        # ── Physics outputs ──────────────────────────────────────────────────
        phys_velocity_out = torch.stack(phys_velocity, dim=2)  # (B, K, S, 2)
        phys_accel_out = torch.stack(phys_accel, dim=2)

        # ── Others aux trajectories ──────────────────────────────────────────
        others_trajs_stacked = (
            torch.stack(all_others_trajs, dim=2)  # (B, N-1, S, 10, 2)
            if all_others_trajs
            else None
        )

        # ── Dense auxiliary (state stream): concat 6 segs → (B, 60, 2) ──────
        dense_pred = torch.cat(all_dense_segs, dim=1)  # (B, 60, 2)

        # ── Coarse auxiliary (intent stream): concat & stack ─────────────────
        # coarse_disp: list of (B, K, L, 2) raw displacements → (B, K, 60, 2)
        coarse_disp_full = torch.cat(all_coarse_trajs, dim=2)  # (B, K, 60, 2)
        # coarse_probs: list of (B, K) → mean across segments
        coarse_probs_full = torch.stack(all_coarse_probs, dim=2).mean(dim=2)  # (B, K)

        return {
            "y_hat": y_hat,
            "pi": pi_logit,
            "scal": scal,
            "heading_hat": heading_hat,
            "conc": conc,
            "phys_velocity": phys_velocity_out,
            "phys_accel": phys_accel_out,
            "traj_segs": traj_segs,
            "others_trajs": others_trajs_stacked,
            # Proposer outputs
            "y_hat_prop": y_hat_prop,
            "scal_prop": scal_prop,
            "heading_hat_prop": heading_hat_prop,
            "conc_prop": conc_prop,
            "traj_segs_prop": traj_segs_prop if self.use_refiner else None,
            # New dual-stream auxiliary outputs
            "dense_pred": dense_pred,              # (B, 60, 2) state aux
            "coarse_disp": coarse_disp_full,       # (B, K, 60, 2) raw displacements
            "coarse_probs": coarse_probs_full,     # (B, K) intent aux probs
            # DeMo-compat aliases
            "new_y_hat": None,
            "new_pi": None,
            "scal_new": None,
        }

    # ────────────────────────────────────────────────────────────────────────
    def forward(self, data: dict, current_epoch: Optional[int] = None) -> dict:
        x_encoder, key_valid_mask, N, M = self._encode_scene(data)
        return self._decode(x_encoder, key_valid_mask, N, M, data, current_epoch=current_epoch)
