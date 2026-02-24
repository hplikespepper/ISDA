"""
Physics State module for ISDA.

State update uses a direct token path (DeMo-style): motion_last → MLP → next state.
Explicit kinematics heads (velocity, acceleration) are kept as read-only supervision
targets for L_phys, but do NOT feed into the state token.

Also handles the segment-boundary continuity (L_cont).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsState(nn.Module):
    """Motion state for ISDA.

    State update: direct token path only (motion_last → state_update MLP).
    Velocity/acceleration heads: supervision-only for L_phys auxiliary loss.
    """

    DT = 0.1  # time step in seconds (Argo2 = 10 Hz)

    def __init__(self, dim: int = 128, **kwargs) -> None:
        super().__init__()
        self.dim = dim

        # Explicit kinematics heads (supervision-only, for L_phys)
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

        # Direct token path: DeMo-style last-token → next state
        self.state_update = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # Initialise per-mode state token (scene-conditioned + intent offset)
        self.state_init = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

    # ────────────────────────────────────────────────────────────────────────
    def init_state_token(
        self, encoding: torch.Tensor, num_modes: int,
        intent_tokens: torch.Tensor = None,
    ) -> torch.Tensor:
        """Initialise state tokens from scene encoding + intent (Fix 2).

        Like DeMo_ar: state = state_init(focal) + intent_tokens.
        This injects per-mode identity into the initial state to prevent
        all modes from starting with identical state representations.

        Args:
            encoding:      (B, N+M, C) scene encoding; uses focal token [0]
            num_modes:     K
            intent_tokens: (B, K, C) or None; if provided, added as mode offset
        Returns:
            state_token: (B, K, C)
        """
        focal_feat = encoding[:, 0]                                 # (B, C)
        base = self.state_init(focal_feat)                         # (B, C)
        state = base.unsqueeze(1).expand(-1, num_modes, -1).contiguous()  # (B, K, C)
        if intent_tokens is not None:
            state = state + intent_tokens                           # (B, K, C)
        return state

    # ────────────────────────────────────────────────────────────────────────
    def extract_kinematics(
        self, motion_last: torch.Tensor
    ):
        """Extract explicit kinematics from the last-step motion query.

        These are supervision-only heads for L_phys; they do NOT feed
        into the state token.

        Args:
            motion_last: (B, K, C)
        Returns:
            velocity: (B, K, 2)
            accel:    (B, K, 2)
        """
        velocity = self.velocity_head(motion_last)    # (B, K, 2)
        accel = self.accel_head(motion_last)           # (B, K, 2)
        return velocity, accel

    # ────────────────────────────────────────────────────────────────────────
    def build_next_state_token(
        self,
        motion_last: torch.Tensor,
    ) -> torch.Tensor:
        """Build next-segment state token via direct token path.

        DeMo-style: motion_last → state_update MLP.
        No physics quantities are injected into the state.

        Args:
            motion_last: (B, K, C) last-step motion query from current segment
        Returns:
            state_token: (B, K, C)
        """
        return self.state_update(motion_last)                       # (B, K, C)

    # ────────────────────────────────────────────────────────────────────────
    @staticmethod
    def physics_consistency_loss(
        velocity_pred: torch.Tensor,
        accel_pred: torch.Tensor,
        seg_pos: torch.Tensor,
        last_pos: torch.Tensor,
        prev_velocity: torch.Tensor = None,
    ) -> torch.Tensor:
        """L_phys: enforce predicted kinematics = finite-difference kinematics.

        v_pred ≈ (last_pos_seg - last_pos) / (L * dt)
        a_pred ≈ (v_pred - prev_velocity) / (L * dt)   [only if prev_velocity given]

        Args:
            velocity_pred:  (B, K, 2) – explicitly predicted end velocity
            accel_pred:     (B, K, 2) – explicitly predicted end acceleration
            seg_pos:        (B, K, L, 2) – predicted trajectory for this segment
            last_pos:       (B, K, 2)    – start position of this segment
            prev_velocity:  (B, K, 2) or None – velocity at start of segment
        Returns:
            scalar loss
        """
        L = seg_pos.size(2)
        dt = PhysicsState.DT

        # Finite-difference velocity: displacement of last step divided by dt
        # Approximate: average velocity over segment ≈ delta_pos / (L * dt)
        seg_end = seg_pos[:, :, -1]                                 # (B, K, 2)
        v_fd = (seg_end - last_pos) / (L * dt)                     # (B, K, 2)
        loss_vel = F.mse_loss(velocity_pred, v_fd.detach())

        if prev_velocity is not None:
            a_fd = (v_fd - prev_velocity) / (L * dt)               # (B, K, 2)
            loss_acc = F.mse_loss(accel_pred, a_fd.detach())
        else:
            loss_acc = velocity_pred.new_zeros(1).squeeze()

        return loss_vel + loss_acc

    # ────────────────────────────────────────────────────────────────────────
    @staticmethod
    def continuity_loss(
        seg_pos: torch.Tensor,
        next_seg_pos: torch.Tensor,
    ) -> torch.Tensor:
        """L_cont: ensure velocity/acceleration continuity at segment boundaries.

        We approximates velocity at segment end and compare with velocity at
        next segment start.

        Args:
            seg_pos:      (B, K, L, 2) current segment
            next_seg_pos: (B, K, L, 2) next segment
        Returns:
            scalar loss
        """
        dt = PhysicsState.DT

        # velocity at end of current segment (last two steps)
        v_cur_end = (seg_pos[:, :, -1] - seg_pos[:, :, -2]) / dt   # (B, K, 2)
        # velocity at start of next segment (first two steps)
        v_next_start = (next_seg_pos[:, :, 1] - next_seg_pos[:, :, 0]) / dt  # (B, K, 2)

        return F.mse_loss(v_cur_end, v_next_start.detach())
