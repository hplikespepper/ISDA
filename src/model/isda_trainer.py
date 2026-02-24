"""
ISDA Trainer (PyTorch Lightning).

Loss design (DeMo-style):
  L_reg:    SmoothL1 position regression on best-intent (DeMo / DeMo_ar style)
  L_reg_prop: SmoothL1 on proposer output (when refiner is used)
    L_head:   Von-Mises NLL heading regression on best-intent (auxiliary)
    L_head_prop: Von-Mises NLL heading regression on proposer output (auxiliary)
  L_cls:    Cross-entropy with label smoothing 0.2 (DeMo / DeMo_ar style)
  L_phys:  Physical consistency for velocity/acceleration heads
  L_cont:  Segment-boundary velocity continuity
  L_others: Auxiliary SmoothL1 for other-agent segment predictions

Best-intent selection: mask-aware mean L2 over full 60-step trajectory.
"""

import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics import MetricCollection

from src.metrics import MR, minADE, minFDE, brier_minFDE
from src.utils.optim import WarmupCosLR
from src.utils.submission_av2 import SubmissionAv2
from src.utils.LaplaceNLLLoss import LaplaceNLLLoss
from src.model.isda_model import ISDAModel
from src.model.layers.physics_state import PhysicsState
from src.model.layers.heading_loss import von_mises_nll


class ISDATrainer(pl.LightningModule):
    """PyTorch Lightning wrapper for ISDA training & evaluation."""

    def __init__(
        self,
        model: dict,
        pretrained_weights: str = None,
        lr: float = 1e-3,
        warmup_epochs: int = 10,
        epochs: int = 60,
        weight_decay: float = 1e-4,
        # ISDA loss weights
        lambda_heading: float = 0.1,
        lambda_phys: float = 0.5,
        lambda_cont: float = 0.2,
        lambda_others: float = 1.0,
    ) -> None:
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.lambda_heading = lambda_heading
        self.lambda_phys = lambda_phys
        self.lambda_cont = lambda_cont
        self.lambda_others = lambda_others
        self.save_hyperparameters()

        # Pop 'type' key if present (hydra compat)
        model.pop("type", None)
        self.net = ISDAModel(**model)

        if pretrained_weights is not None:
            self.net.load_from_checkpoint(pretrained_weights)
            print("Pretrained weights loaded.")

        self.submission_handler = SubmissionAv2()

        metrics = MetricCollection(
            {
                "minADE1": minADE(k=1),
                "minADE6": minADE(k=6),
                "minFDE1": minFDE(k=1),
                "minFDE6": minFDE(k=6),
                "MR": MR(),
                "b-minFDE6": brier_minFDE(k=6),
            }
        )
        self.val_metrics = metrics.clone(prefix="val_")
        self.laplace_loss = LaplaceNLLLoss(best_intent_mode='full_traj')

    # ────────────────────────────────────────────────────────────────────────
    def _register_tensorboard_layout(self) -> None:
        """Register TensorBoard custom scalar groups for easier analysis."""
        if self.logger is None:
            return
        experiment = getattr(self.logger, "experiment", None)
        add_custom_scalars = getattr(experiment, "add_custom_scalars", None)
        if add_custom_scalars is None:
            return

        layout = {
            "01_Loss_Overview": {
                "train_total": ["Multiline", ["train/loss"]],
                "val_total": ["Multiline", ["val/loss"]],
                "train_core": ["Multiline", ["train/l_reg", "train/l_reg_prop", "train/l_head", "train/l_head_prop", "train/l_cls", "train/l_laplace", "train/l_phys", "train/l_cont", "train/l_others"]],
                "val_core": ["Multiline", ["val/l_reg", "val/l_reg_prop", "val/l_head", "val/l_head_prop", "val/l_cls", "val/l_laplace", "val/l_phys", "val/l_cont", "val/l_others"]],
                "train_weighted": ["Multiline", ["train/l_head_w", "train/l_head_prop_w", "train/l_phys_w", "train/l_cont_w", "train/l_others_w"]],
                "val_weighted": ["Multiline", ["val/l_head_w", "val/l_head_prop_w", "val/l_phys_w", "val/l_cont_w", "val/l_others_w"]],
            },
            "02_Mode_Behavior": {
                "train_pi_entropy": ["Multiline", ["train/pi_entropy"]],
                "val_pi_entropy": ["Multiline", ["val/pi_entropy"]],
            },
            "03_Final_Val_Metrics": {
                "val_minADE": ["Multiline", ["val_minADE1", "val_minADE6"]],
                "val_minFDE": ["Multiline", ["val_minFDE1", "val_minFDE6", "val_b-minFDE6"]],
                "val_MR": ["Multiline", ["val_MR"]],
            },
            "04_Segment_Displacement": {
                "seg_ade": [
                    "Multiline",
                    [
                        "train/seg0_ade", "train/seg1_ade", "train/seg2_ade",
                        "train/seg3_ade", "train/seg4_ade", "train/seg5_ade",
                    ],
                ],
                "seg_fde": [
                    "Multiline",
                    [
                        "train/seg0_fde", "train/seg1_fde", "train/seg2_fde",
                        "train/seg3_fde", "train/seg4_fde", "train/seg5_fde",
                    ],
                ],
            },
        }
        add_custom_scalars(layout)

    # ────────────────────────────────────────────────────────────────────────
    def forward(self, data):
        return self.net(data, current_epoch=int(self.current_epoch))

    # ════════════════════════════════════════════════════════════════════════
    # Loss computation
    # ════════════════════════════════════════════════════════════════════════

    def _select_best_intent(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        focal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mask-aware mean L2 over full 60-step trajectory.

        Args:
            y_hat:      (B, K, T, 2)
            y:          (B, T, 2)
            focal_mask: (B, T) bool  True = valid
        Returns:
            best_intent: (B,) long indices
        """
        l2 = torch.linalg.norm(
            y_hat[..., :2] - y.unsqueeze(1), dim=-1
        )                                                           # (B, K, T)
        l2 = (l2 * focal_mask.unsqueeze(1).float()).sum(dim=-1)    # (B, K)
        denom = focal_mask.float().sum(dim=-1, keepdim=True).clamp(min=1)  # (B,1)
        l2 = l2 / denom                                            # (B, K)
        return l2.argmin(dim=-1)                                    # (B,)

    # ────────────────────────────────────────────────────────────────────────
    def _smooth_l1_reg_loss(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        focal_mask: torch.Tensor,
        best_intent: torch.Tensor,
    ) -> torch.Tensor:
        """SmoothL1 position regression on best-intent (DeMo / DeMo_ar style).

        Primary regression loss — mask-aware, scale-free.
        """
        B = y_hat.size(0)
        batch_idx = torch.arange(B, device=y_hat.device)
        y_hat_best = y_hat[batch_idx, best_intent]                 # (B, T, 2)

        reg_mask = focal_mask.unsqueeze(-1).expand_as(y)           # (B, T, 2)
        if reg_mask.any():
            return F.smooth_l1_loss(y_hat_best[reg_mask], y[reg_mask])
        return y_hat_best.new_tensor(0.0)

    # ────────────────────────────────────────────────────────────────────────
    def _physics_loss(
        self,
        out: dict,
        data: dict,
        best_intent: torch.Tensor,
        return_segments: bool = False,
    ):
        """L_phys: predicted velocity/accel vs finite-difference kinematics.

        We compute per-segment over the best-intent mode only, then average.
        Uses proposer's traj_segs when refiner is used (velocity/accel heads
        are on proposer features, so FD should match proposer trajectory).
        """
        S = ISDAModel.NUM_SEGMENTS
        traj_segs = out.get("traj_segs_prop") or out["traj_segs"]
        vel_pred = out["phys_velocity"]         # (B, K, S, 2)
        acc_pred = out["phys_accel"]            # (B, K, S, 2)

        B = vel_pred.size(0)
        batch_idx = torch.arange(B, device=vel_pred.device)
        # Select best intent
        vel_best = vel_pred[batch_idx, best_intent]    # (B, S, 2)
        acc_best = acc_pred[batch_idx, best_intent]    # (B, S, 2)

        total = 0.0
        seg_losses = []
        prev_vel = None
        for s in range(S):
            seg_pos_best = traj_segs[s][batch_idx, best_intent]   # (B, L, 2)
            # Start position of this segment
            if s == 0:
                start_pos = data["x_positions"][:, 0, -1]         # (B, 2)
            else:
                start_pos = traj_segs[s - 1][batch_idx, best_intent, -1]  # (B, 2)

            # Add batch dimension for PhysicsState API
            seg_pos_b = seg_pos_best.unsqueeze(0)    # not needed - already (B,L,2)
            v_pred_s = vel_best[:, s]                # (B, 2)
            a_pred_s = acc_best[:, s]                # (B, 2)

            L = seg_pos_best.size(1)
            dt = PhysicsState.DT
            seg_end = seg_pos_best[:, -1]            # (B, 2)
            v_fd = (seg_end - start_pos) / (L * dt)  # (B, 2)
            loss_v = F.mse_loss(v_pred_s, v_fd.detach())

            if prev_vel is not None:
                a_fd = (v_fd - prev_vel) / (L * dt)
                loss_a = F.mse_loss(a_pred_s, a_fd.detach())
            else:
                loss_a = v_pred_s.new_zeros(1).squeeze()

            seg_loss = loss_v + loss_a
            total = total + seg_loss
            seg_losses.append(seg_loss.detach())
            prev_vel = v_fd.detach()

        loss_mean = total / S
        if return_segments:
            return loss_mean, seg_losses
        return loss_mean

    # ────────────────────────────────────────────────────────────────────────
    def _heading_aux_loss(
        self,
        pred_heading: torch.Tensor,
        pred_conc: torch.Tensor,
        target_heading: torch.Tensor,
        focal_mask: torch.Tensor,
        best_intent: torch.Tensor,
    ) -> torch.Tensor:
        """Auxiliary heading regression with von Mises NLL on best-intent.

        Args:
            pred_heading:  (B, K, 60)
            pred_conc:     (B, K, 60)
            target_heading:(B, 60)
            focal_mask:    (B, 60) bool
            best_intent:   (B,)
        Returns:
            Scalar mean NLL over valid timesteps.
        """
        if target_heading is None:
            return torch.zeros(1, device=pred_heading.device).squeeze()

        B = pred_heading.size(0)
        batch_idx = torch.arange(B, device=pred_heading.device)
        pred_head_best = pred_heading[batch_idx, best_intent]             # (B, 60)
        pred_conc_best = pred_conc[batch_idx, best_intent].clamp(min=1e-6)  # (B, 60)

        valid = focal_mask & torch.isfinite(target_heading)
        if valid.sum() == 0:
            return torch.zeros(1, device=pred_heading.device).squeeze()

        nll = von_mises_nll(pred_head_best, target_heading, pred_conc_best)  # (B, 60)
        return nll[valid].mean()

    # ────────────────────────────────────────────────────────────────────────
    def _continuity_loss(
        self,
        out: dict,
        best_intent: torch.Tensor,
        return_segments: bool = False,
    ):
        """L_cont: velocity continuity at segment boundaries."""
        traj_segs = out["traj_segs"]            # list of S × (B, K, L, 2)
        S = len(traj_segs)
        B = traj_segs[0].size(0)
        batch_idx = torch.arange(B, device=traj_segs[0].device)
        dt = PhysicsState.DT

        total = 0.0
        boundary_losses = []
        for s in range(S - 1):
            seg_cur = traj_segs[s][batch_idx, best_intent]         # (B, L, 2)
            seg_next = traj_segs[s + 1][batch_idx, best_intent]    # (B, L, 2)
            v_end = (seg_cur[:, -1] - seg_cur[:, -2]) / dt         # (B, 2)
            v_start = (seg_next[:, 1] - seg_next[:, 0]) / dt       # (B, 2)
            loss_s = F.mse_loss(v_end, v_start.detach())
            total = total + loss_s
            boundary_losses.append(loss_s.detach())
        loss_mean = total / (S - 1)
        if return_segments:
            return loss_mean, boundary_losses
        return loss_mean

    # ────────────────────────────────────────────────────────────────────────
    def _segment_disp(
        self,
        out: dict,
        y: torch.Tensor,
        focal_mask: torch.Tensor,
        best_intent: torch.Tensor,
    ) -> dict:
        """Per-segment diagnostics for AR analysis (ADE/FDE per segment)."""
        traj_segs = out["traj_segs"]
        S = len(traj_segs)
        B = traj_segs[0].size(0)
        L = traj_segs[0].size(2)
        batch_idx = torch.arange(B, device=traj_segs[0].device)

        disp = {}
        for s in range(S):
            pred = traj_segs[s][batch_idx, best_intent]            # (B, L, 2)
            gt = y[:, s * L:(s + 1) * L]                           # (B, L, 2)
            mask = focal_mask[:, s * L:(s + 1) * L].float()        # (B, L)

            l2 = torch.linalg.norm(pred - gt, dim=-1)              # (B, L)
            ade = (l2 * mask).sum() / mask.sum().clamp(min=1)

            end_mask = mask[:, -1]
            fde_raw = torch.linalg.norm(pred[:, -1] - gt[:, -1], dim=-1)
            fde = (fde_raw * end_mask).sum() / end_mask.sum().clamp(min=1)

            disp[f"seg{s}_ade"] = ade.item()
            disp[f"seg{s}_fde"] = fde.item()

        return disp

    # ────────────────────────────────────────────────────────────────────────
    def _others_loss(self, out: dict, data: dict) -> torch.Tensor:
        """L_others: auxiliary SmoothL1 for other-agent segment predictions."""
        others_trajs = out.get("others_trajs")
        if others_trajs is None:
            return torch.zeros(1, device=data["target"].device).squeeze()

        # others_trajs: (B, N-1, S, 10, 2)  – predicted
        B, N_oth, S, L, _ = others_trajs.shape
        target_others = data["target"][:, 1:N_oth + 1]             # (B, N-1, 60, 2)
        target_mask = data["target_mask"][:, 1:N_oth + 1]          # (B, N-1, 60)

        # Only match available other agents
        actual_n = min(N_oth, target_others.size(1))
        if actual_n == 0:
            return torch.zeros(1, device=others_trajs.device).squeeze()

        pred = others_trajs[:, :actual_n]                          # (B, n, S, 10, 2)
        pred = pred.reshape(B, actual_n, S * L, 2)                 # (B, n, 60, 2)

        others_center = data["x_centers"][:, 1:actual_n + 1]      # (B, n, 2)
        pred = pred - others_center.unsqueeze(2)                   # (B, n, 60, 2)

        gt = target_others[:, :actual_n]                           # (B, n, 60, 2)
        mask = target_mask[:, :actual_n]                           # (B, n, 60)

        valid = mask.reshape(-1)
        if valid.sum() == 0:
            return torch.zeros(1, device=pred.device).squeeze()

        pred_flat = pred.reshape(-1, 2)[valid]
        gt_flat = gt.reshape(-1, 2)[valid]
        return F.smooth_l1_loss(pred_flat, gt_flat)

    # ────────────────────────────────────────────────────────────────────────
    def cal_loss(self, out: dict, data: dict) -> tuple:
        """Compute total ISDA loss and return (loss, disp_dict)."""
        y_hat = out["y_hat"]                    # (B, K, 60, 2)
        scal = out["scal"]                      # (B, K, 60, 2)
        heading_hat = out["heading_hat"]        # (B, K, 60)
        conc = out["conc"]                      # (B, K, 60)
        pi = out["pi"]                          # (B, K)

        y = data["target"][:, 0]               # (B, 60, 2)
        target_heading = data.get("target_heading", None)
        if target_heading is not None:
            target_heading = target_heading[:, 0]        # (B, 60)
        focal_mask = data["target_mask"][:, 0].bool()  # (B, 60)

        # ── Best-intent selection (full trajectory, mask-aware) ──────────────
        best_intent = self._select_best_intent(y_hat, y, focal_mask)

        # ── L_reg (SmoothL1, DeMo / DeMo_ar style) ──────────────────────────
        l_reg = self._smooth_l1_reg_loss(y_hat, y, focal_mask, best_intent)

        # ── L_reg_prop (proposer auxiliary SmoothL1, if refiner is used) ────
        l_reg_prop = torch.zeros(1, device=y_hat.device).squeeze()
        if out.get("y_hat_prop") is not None:
            l_reg_prop = self._smooth_l1_reg_loss(
                out["y_hat_prop"], y, focal_mask, best_intent
            )

        # ── L_head / L_head_prop (von-Mises auxiliary heading regression) ──
        l_head = self._heading_aux_loss(
            heading_hat, conc, target_heading, focal_mask, best_intent
        )

        l_head_prop = torch.zeros(1, device=y_hat.device).squeeze()
        if out.get("heading_hat_prop") is not None and out.get("conc_prop") is not None:
            l_head_prop = self._heading_aux_loss(
                out["heading_hat_prop"],
                out["conc_prop"],
                target_heading,
                focal_mask,
                best_intent,
            )

        # ── L_cls (cross-entropy with label smoothing, DeMo / DeMo_ar style) ─
        l_cls = F.cross_entropy(pi, best_intent.detach(), label_smoothing=0.2)

        # ── L_laplace (Laplace NLL + soft cross-entropy, DeMo / DeMo_ar style)
        l_laplace = self.laplace_loss.compute(
            {'traj': y_hat, 'scale': scal, 'probs': pi, 'focal_mask': focal_mask.float()},
            y,
        )

        # ── L_laplace_prop (Laplace NLL + soft cross-entropy for proposer) ───
        l_laplace_prop = torch.zeros(1, device=y_hat.device).squeeze()
        if out.get("y_hat_prop") is not None and out.get("scal_prop") is not None:
            l_laplace_prop = self.laplace_loss.compute(
                {'traj': out["y_hat_prop"], 'scale': out["scal_prop"], 'probs': pi, 'focal_mask': focal_mask.float()},
                y,
            )

        # ── L_phys ───────────────────────────────────────────────────────────
        l_phys = self._physics_loss(out, data, best_intent)

        # ── L_cont ───────────────────────────────────────────────────────────
        l_cont = self._continuity_loss(out, best_intent)

        # ── L_others ─────────────────────────────────────────────────────────
        l_others = self._others_loss(out, data)

        # ── Total ────────────────────────────────────────────────────────────
        loss = (
            l_reg
            + l_reg_prop
            + self.lambda_heading * l_head
            + self.lambda_heading * l_head_prop
            + l_cls
            + l_laplace
            + l_laplace_prop
            + self.lambda_phys * l_phys
            + self.lambda_cont * l_cont
            + self.lambda_others * l_others
        )

        disp = {
            "loss": loss.item(),
            "l_reg": l_reg.item(),
            "l_reg_prop": l_reg_prop.item() if isinstance(l_reg_prop, torch.Tensor) else float(l_reg_prop),
            "l_head": l_head.item() if isinstance(l_head, torch.Tensor) else float(l_head),
            "l_head_prop": l_head_prop.item() if isinstance(l_head_prop, torch.Tensor) else float(l_head_prop),
            "l_cls": l_cls.item(),
            "l_laplace": l_laplace.item(),
            "l_laplace_prop": l_laplace_prop.item() if isinstance(l_laplace_prop, torch.Tensor) else float(l_laplace_prop),
            "l_phys": l_phys.item() if isinstance(l_phys, torch.Tensor) else float(l_phys),
            "l_cont": l_cont.item() if isinstance(l_cont, torch.Tensor) else float(l_cont),
            "l_others": l_others.item() if isinstance(l_others, torch.Tensor) else float(l_others),
            "l_head_w": (self.lambda_heading * l_head).item() if isinstance(l_head, torch.Tensor) else float(self.lambda_heading * l_head),
            "l_head_prop_w": (self.lambda_heading * l_head_prop).item() if isinstance(l_head_prop, torch.Tensor) else float(self.lambda_heading * l_head_prop),
            "l_phys_w": (self.lambda_phys * l_phys).item() if isinstance(l_phys, torch.Tensor) else float(self.lambda_phys * l_phys),
            "l_cont_w": (self.lambda_cont * l_cont).item() if isinstance(l_cont, torch.Tensor) else float(self.lambda_cont * l_cont),
            "l_others_w": (self.lambda_others * l_others).item() if isinstance(l_others, torch.Tensor) else float(self.lambda_others * l_others),
        }

        probs = torch.softmax(pi.detach(), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        disp["pi_entropy"] = entropy.item()

        seg_disp = self._segment_disp(out, y, focal_mask, best_intent)
        disp.update(seg_disp)

        return loss, disp

    # ════════════════════════════════════════════════════════════════════════
    # Lightning hooks
    # ════════════════════════════════════════════════════════════════════════

    def training_step(self, data, batch_idx):
        if isinstance(data, list):
            data = data[-1]
        out = self(data)
        loss, loss_dict = self.cal_loss(out, data)
        for k, v in loss_dict.items():
            self.log(
                f"train/{k}", v,
                on_step=True, on_epoch=True, prog_bar=False, sync_dist=True,
            )
        return loss

    def validation_step(self, data, batch_idx):
        if isinstance(data, list):
            data = data[-1]
        out = self(data)
        _, loss_dict = self.cal_loss(out, data)
        for k, v in loss_dict.items():
            self.log(
                f"val/{k}", v,
                on_step=False, on_epoch=True, prog_bar=False, sync_dist=True,
                batch_size=1,
            )
        metrics = self.val_metrics(out, data["target"][:, 0])
        self.log_dict(
            metrics,
            prog_bar=True, on_step=False, on_epoch=True, batch_size=1, sync_dist=True,
        )

    def on_fit_start(self) -> None:
        if self.trainer.is_global_zero:
            self._register_tensorboard_layout()

    def on_test_start(self) -> None:
        save_dir = Path("./submission")
        save_dir.mkdir(exist_ok=True)
        self.submission_handler = SubmissionAv2(save_dir=save_dir)

    def test_step(self, data, batch_idx) -> None:
        if isinstance(data, list):
            data = data[-1]
        out = self(data)
        self.submission_handler.format_data(data, out["y_hat"], out["pi"])

    def on_test_end(self) -> None:
        self.submission_handler.generate_submission_file()

    # ────────────────────────────────────────────────────────────────────────
    def configure_optimizers(self):
        decay, no_decay = set(), set()
        whitelist = (
            nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
            nn.MultiheadAttention, nn.LSTM, nn.GRU,
        )
        blacklist = (
            nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
            nn.SyncBatchNorm, nn.LayerNorm, nn.Embedding,
        )
        for mod_name, mod in self.named_modules():
            for par_name, p in mod.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue
                full = f"{mod_name}.{par_name}" if mod_name else par_name
                if "bias" in par_name:
                    no_decay.add(full)
                elif "weight" in par_name:
                    if isinstance(mod, whitelist):
                        decay.add(full)
                    elif isinstance(mod, blacklist):
                        no_decay.add(full)
                else:
                    no_decay.add(full)

        param_dict = {n: p for n, p in self.named_parameters() if p.requires_grad}
        optim_groups = [
            {
                "params": [param_dict[n] for n in sorted(decay)],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [param_dict[n] for n in sorted(no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(
            optim_groups, lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self.lr,
            min_lr=1e-5,
            warmup_epochs=self.warmup_epochs,
            epochs=self.epochs,
        )
        return [optimizer], [scheduler]
