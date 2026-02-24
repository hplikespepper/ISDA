"""
ISDA: Intent-State Decoupled Autoregressive Prediction.

Model structure:
  ┌─── Scene Encoder (from DeMo) ────────────────────────────────────────┐
  │  Agent Mamba + Lane MLP + Type/Pos embed + Scene Transformer          │
  └──────────────────────────────────────────────────────────────────────┘
              ↓ encoding (B, N+M, C)
  ┌─── ISDA Dual-Stream Decoder ─────────────────────────────────────────┐
  │  1. Init intent tokens (IntentStream)                                  │
  │  2. Init state  tokens (PhysicsState)                                  │
  │  3. AR loop for S=6 segments × L=10 steps                             │
  │     a. ContextUpdate – map relpos + social update                      │
  │     b. MotionStream  – cross-attn + BiMamba + output heads             │
  │     c. PhysicsState  – extract kinematics + build next state token     │
  │     d. IntentStream  – coarse-to-fine refine with motion feedback      │
  └──────────────────────────────────────────────────────────────────────┘
              ↓ y_hat (B,K,60,2), scal (B,K,60,2),
                heading_hat (B,K,60), conc (B,K,60), pi (B,K)
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers.lane_embedding import LaneEmbeddingLayer
from .layers.transformer_blocks import Block, Cross_Block
from .layers.mamba.vim_mamba import create_block
from .layers.intent_stream import IntentStream
from .layers.motion_stream import MotionStream, MotionRefiner
from .layers.context_update import ContextUpdate
from .layers.physics_state import PhysicsState

from timm.models.layers import DropPath
try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


class ISDAModel(nn.Module):
    """ISDA: Intent-State Decoupled Autoregressive Trajectory Predictor."""

    NUM_SEGMENTS = 6
    SEGMENT_LEN = 10
    FUTURE_STEPS = 60    # = NUM_SEGMENTS * SEGMENT_LEN

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop_path: float = 0.2,
        future_steps: int = 60,
        num_modes: int = 6,
        use_social_update: bool = True,
        intent_coarse_to_fine: bool = False,
        use_heading: bool = True,
        detach_intent_input_mode: str = "no_detach",
        detach_intent_switch_epoch: int = 40,
        intent_update: bool = True,
        pi_mode: str = "fusion",
        motion_mode: str = "base",
        use_refiner: bool = True,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.num_modes = num_modes
        self.use_social_update = use_social_update
        self.use_heading = use_heading
        self.detach_intent_input_mode = detach_intent_input_mode
        self.detach_intent_switch_epoch = detach_intent_switch_epoch
        self.intent_update = intent_update
        self.pi_mode = pi_mode
        self.motion_mode = motion_mode
        self.use_refiner = use_refiner

        valid_modes = {"no_detach", "detach", "2_stages"}
        if self.detach_intent_input_mode not in valid_modes:
            raise ValueError(
                f"Invalid detach_intent_input_mode: {self.detach_intent_input_mode}. "
                f"Choose from {sorted(valid_modes)}"
            )

        # ════════════════════════════════════════════════════════════════════
        # Scene Encoder  (identical to DeMo)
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
        # ISDA Decoder Modules
        # ════════════════════════════════════════════════════════════════════

        # Time query for 60 future steps (shared across segments)
        self.time_embedding_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )

        # Intent stream
        self.intent_stream = IntentStream(
            dim=embed_dim,
            num_modes=num_modes,
            intent_coarse_to_fine=intent_coarse_to_fine,
        )
        if not self.intent_update:
            self.intent_stream.freeze_update_path()

        # Motion stream (per-segment decoder)
        self.motion_stream = MotionStream(
            dim=embed_dim,
            num_modes=num_modes,
            num_segments=self.NUM_SEGMENTS,
            segment_len=self.SEGMENT_LEN,
            motion_mode=motion_mode,
            return_refiner_features=use_refiner,
        )

        # Motion refiner (DONUT-style residual correction)
        if self.use_refiner:
            self.motion_refiner = MotionRefiner(
                dim=embed_dim,
                num_modes=num_modes,
                segment_len=self.SEGMENT_LEN,
            )

        # Context update
        self.context_update = ContextUpdate(
            dim=embed_dim, use_social_update=use_social_update
        )

        # Physics / state
        self.physics_state = PhysicsState(dim=embed_dim)

        # ── Mode probability (pi) from motion stream ─────────────────────────
        # pi_mode="fusion":  intent (Q) attends to motion (KV), then cat
        # pi_mode="motion":  pure motion pooling, no intent involvement
        valid_pi_modes = {"fusion", "motion"}
        if self.pi_mode not in valid_pi_modes:
            raise ValueError(
                f"Invalid pi_mode: {self.pi_mode}. "
                f"Choose from {sorted(valid_pi_modes)}"
            )

        if self.pi_mode == "fusion":
            # Cross-attention: intent_tokens (Q) attend to all segments' motion_last (KV)
            self.pi_motion_aggregator = Cross_Block(dim=embed_dim)
            # pi_head takes concatenated [intent_tokens || motion_aggregated]
            self.pi_head = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, 1),
            )
        else:  # "motion"
            # Temporal cross-attention to aggregate S motion_last features
            # Uses a learnable query token per mode to read all segments
            self.pi_motion_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
            self.pi_motion_temporal_attn = Cross_Block(dim=embed_dim)
            self.pi_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, 1),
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
            x_encoder: (B, N+M, C)
            key_valid_mask: (B, N+M) bool
            N: number of agents in this batch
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

        # Unidirectional Mamba for temporal agent encoding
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
        actor_feat = actor_feat[:, -1]                              # last step
        actor_feat_tmp = torch.zeros(
            B * N, actor_feat.shape[-1], device=actor_feat.device
        )
        actor_feat_tmp[hist_feat_key_valid] = actor_feat
        actor_feat = actor_feat_tmp.view(B, N, actor_feat.shape[-1])  # (B, N, C)

        # Lane encoding
        lane_valid_mask = data["lane_valid_mask"]
        lane_normalized = data["lane_positions"] - data["lane_centers"].unsqueeze(-2)
        lane_normalized = torch.cat(
            [lane_normalized, lane_valid_mask[..., None]], dim=-1
        )
        B, M, Ll, Dl = lane_normalized.shape
        lane_feat = self.lane_embed(lane_normalized.view(-1, Ll, Dl).contiguous())
        lane_feat = lane_feat.view(B, M, -1)                       # (B, M, C)

        # Type + position embeddings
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

        # Scene context
        x_encoder = torch.cat([actor_feat, lane_feat], dim=1)       # (B, N+M, C)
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
        """ISDA dual-stream AR decoding loop."""
        B = x_encoder.size(0)
        K = self.num_modes
        S = self.NUM_SEGMENTS
        L = self.SEGMENT_LEN

        # ── Split social and map encodings ───────────────────────────────────
        social_encoding = x_encoder[:, :N]                         # (B, N, C)
        map_encoding = x_encoder[:, N:]                            # (B, M, C)

        social_mask = ~data["x_key_valid_mask"]                    # (B, N) True=ignore
        map_mask = ~data["lane_key_valid_mask"]                    # (B, M) True=ignore

        # ── Initialise intent and state ──────────────────────────────────────
        intent_tokens = self.intent_stream.init_intent_tokens(x_encoder)  # (B,K,C)
        state_token = self.physics_state.init_state_token(
            x_encoder, K, intent_tokens=intent_tokens
        )                                                          # (B,K,C)

        # Focal agent initial position: last historical step
        last_pos = (
            data["x_positions"][:, 0, -1]
            .unsqueeze(1)
            .expand(-1, K, -1)
            .contiguous()
        )  # (B, K, 2)

        # Other agents' initial positions (for l_others auxiliary loss)
        others_last_pos: Optional[torch.Tensor] = None
        if N > 1:
            others_last_pos = data["x_positions"][:, 1:N, -1]     # (B, N-1, 2)

        # ── Time query (60 time steps) ───────────────────────────────────────
        time = torch.arange(self.FUTURE_STEPS, device=x_encoder.device) * 0.1 + 0.1
        time = time.unsqueeze(-1)                                  # (60, 1)
        base_time_query = self.time_embedding_mlp(time)            # (60, C)
        base_time_query = base_time_query.unsqueeze(0).expand(B, -1, -1)  # (B,60,C)

        # ── AR loop ──────────────────────────────────────────────────────────
        traj_segs, scale_segs, heading_segs, conc_segs = [], [], [], []
        traj_segs_prop, scale_segs_prop = [], []
        heading_segs_prop, conc_segs_prop = [], []
        all_others_trajs = []    # auxiliary social prediction targets
        phys_velocity, phys_accel = [], []
        motion_lasts = []        # collect per-segment motion features for pi
        last_scale_end: Optional[torch.Tensor] = None

        # Social tokens used by focal cross-attn (updated each segment)
        social_others_for_focal = social_encoding[:, 1:] if N > 1 else None  # (B, N-1, C)
        # Dedicated rollout state for others trajectory prediction (decoupled)
        others_rollout_state = social_encoding[:, 1:] if N > 1 else None      # (B, N-1, C)

        for seg_idx in range(S):
            # Focal position for map update: mean across modes (detached)
            focal_pos_for_update = last_pos.mean(dim=1).detach()   # (B, 2)

            # ── 1) Context update ────────────────────────────────────────────
            lane_centers = data["lane_centers"]                    # (B, M, 2)
            (
                map_enc_cur,
                social_others_updated,
                others_rollout_state_next,
                others_last_pos_next,
                others_traj,
            ) = \
                self.context_update(
                    map_encoding=map_encoding,
                    social_token_focal=social_others_for_focal if N > 1 else social_encoding,
                    others_rollout_state=others_rollout_state if N > 1 else social_encoding,
                    lane_centers=lane_centers,
                    focal_pos=focal_pos_for_update,
                    others_last_pos=others_last_pos if N > 1 else None,
                )
            if others_last_pos_next is not None:
                others_last_pos = others_last_pos_next
            if N > 1:
                social_others_for_focal = social_others_updated
                others_rollout_state = others_rollout_state_next
            if others_traj is not None:
                all_others_trajs.append(others_traj)

            # Include focal agent in social for cross-attn
            social_enc_full = (
                torch.cat([social_encoding[:, :1], social_others_for_focal], dim=1)
                if N > 1
                else social_encoding
            )                                                      # (B, N, C)
            social_mask_full = social_mask                         # (B, N)

            # ── 2) Motion stream ─────────────────────────────────────────────
            time_query_seg = base_time_query[:, seg_idx * L: (seg_idx + 1) * L]

            # Build motion_history for cross-segment temporal attention
            motion_history = None
            if self.motion_mode == "temporal_attn" and len(motion_lasts) > 0:
                # Stack all previous segments' motion_last: (B, K, num_prev, C)
                motion_history = torch.stack(motion_lasts, dim=2)

            (
                seg_pos_prop,
                seg_scale_prop,
                seg_heading_prop,
                seg_conc_prop,
                motion_last,
                scale_end,
                proposer_features,
            ) = self.motion_stream(
                time_query=time_query_seg,
                intent_tokens=intent_tokens,
                state_token=state_token,
                social_encoding=social_enc_full,
                map_encoding=map_enc_cur,
                last_pos=last_pos,
                seg_idx=seg_idx,
                social_mask=social_mask_full,
                map_mask=map_mask,
                last_scale_end=last_scale_end,
                motion_history=motion_history,
            )

            last_scale_end = scale_end

            # Store proposer outputs
            traj_segs_prop.append(seg_pos_prop)
            scale_segs_prop.append(seg_scale_prop)
            heading_segs_prop.append(seg_heading_prop)
            conc_segs_prop.append(seg_conc_prop)

            # ── 2b) Refiner (DONUT-style residual correction) ────────────────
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
                    social_encoding=social_enc_full,
                    map_encoding=map_enc_cur,
                    social_mask=social_mask_full,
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
            motion_lasts.append(motion_last)         # (B, K, C)

            # ── 3) Update carry-over position (stop-gradient for AR stability) ─
            # Use REFINED position when refiner is enabled
            seg_end_pos = seg_pos[:, :, -1].detach()               # (B, K, 2)

            # ── 4) Physics state ──────────────────────────────────────────
            velocity, accel = self.physics_state.extract_kinematics(motion_last)
            phys_velocity.append(velocity)
            phys_accel.append(accel)
            # Direct token path: motion_last → next state (no physics injection)
            state_token = self.physics_state.build_next_state_token(
                motion_last=motion_last,
            )

            # ── 5) Intent refine (optional) ─────────────────────────────────
            if self.intent_update:
                if self.detach_intent_input_mode == "detach":
                    detach_motion_input = True
                elif self.detach_intent_input_mode == "no_detach":
                    detach_motion_input = False
                else:
                    detach_motion_input = (current_epoch is not None and current_epoch < self.detach_intent_switch_epoch)

                intent_tokens = self.intent_stream.refine(
                    intent_tokens=intent_tokens,
                    context=map_enc_cur,
                    motion_last=motion_last,
                    seg_idx=seg_idx,
                    context_mask=map_mask,
                    detach_motion_input=detach_motion_input,
                )

            last_pos = seg_end_pos                                 # (B, K, 2)

        # ── Assemble outputs ─────────────────────────────────────────────────
        y_hat = torch.cat(traj_segs, dim=2)                        # (B, K, 60, 2)
        scal = torch.cat(scale_segs, dim=2)                        # (B, K, 60, 2)
        heading_hat = torch.cat(heading_segs, dim=2)               # (B, K, 60)
        conc = torch.cat(conc_segs, dim=2)                         # (B, K, 60)

        # Assemble proposer outputs (for auxiliary loss when refiner is used)
        if self.use_refiner:
            y_hat_prop = torch.cat(traj_segs_prop, dim=2)          # (B, K, 60, 2)
            scal_prop = torch.cat(scale_segs_prop, dim=2)          # (B, K, 60, 2)
            heading_hat_prop = torch.cat(heading_segs_prop, dim=2) # (B, K, 60)
            conc_prop = torch.cat(conc_segs_prop, dim=2)           # (B, K, 60)
        else:
            y_hat_prop = scal_prop = heading_hat_prop = conc_prop = None

        # ── Mode probability: motion-aware pi ──────────────────────────────
        # Stack all segments' motion features: (B, K, S, C)
        motion_all = torch.stack(motion_lasts, dim=2)              # (B, K, S, C)
        C = intent_tokens.size(-1)

        if self.pi_mode == "fusion":
            # Intent (Q) attends to all motion segments (KV)
            intent_q = intent_tokens.reshape(B * K, 1, C)          # (B*K, 1, C)
            motion_kv = motion_all.reshape(B * K, S, C)            # (B*K, S, C)
            motion_agg = self.pi_motion_aggregator(
                intent_q, motion_kv
            ).reshape(B, K, C)                                     # (B, K, C)
            pi_input = torch.cat([intent_tokens, motion_agg], dim=-1)  # (B, K, 2C)
            pi_logit = self.pi_head(pi_input).squeeze(-1)          # (B, K)
        else:  # "motion"
            # Learnable query attends to motion segments (pure motion pi)
            pi_q = self.pi_motion_query.expand(B * K, -1, -1)      # (B*K, 1, C)
            motion_kv = motion_all.reshape(B * K, S, C)            # (B*K, S, C)
            motion_agg = self.pi_motion_temporal_attn(
                pi_q, motion_kv
            ).reshape(B, K, C)                                     # (B, K, C)
            pi_logit = self.pi_head(motion_agg).squeeze(-1)        # (B, K)

        # Stack physics outputs  (B, K, S, 2)
        phys_velocity_out = torch.stack(phys_velocity, dim=2)      # (B, K, S, 2)
        phys_accel_out = torch.stack(phys_accel, dim=2)            # (B, K, S, 2)

        # Others aux trajectories: list of len S of (B, N-1, 10, 2)
        others_trajs_stacked = (
            torch.stack(all_others_trajs, dim=2)                   # (B,N-1,S,10,2)
            if all_others_trajs
            else None
        )

        return {
            "y_hat": y_hat,
            "pi": pi_logit,
            "scal": scal,
            "heading_hat": heading_hat,
            "conc": conc,
            "phys_velocity": phys_velocity_out,    # for L_phys
            "phys_accel": phys_accel_out,           # for L_phys
            "traj_segs": traj_segs,                 # list of (B,K,L,2) for L_cont
            "others_trajs": others_trajs_stacked,   # for L_others aux loss
            # Proposer outputs for auxiliary loss (None if no refiner)
            "y_hat_prop": y_hat_prop,
            "scal_prop": scal_prop,
            "heading_hat_prop": heading_hat_prop,
            "conc_prop": conc_prop,
            "traj_segs_prop": traj_segs_prop if self.use_refiner else None,
            # DeMo-compat aliases (used by val metrics & submission)
            "new_y_hat": None,
            "new_pi": None,
            "scal_new": None,
        }

    # ────────────────────────────────────────────────────────────────────────
    def forward(self, data: dict, current_epoch: Optional[int] = None) -> dict:
        x_encoder, key_valid_mask, N, M = self._encode_scene(data)
        return self._decode(x_encoder, key_valid_mask, N, M, data, current_epoch=current_epoch)
