"""
Extended Argo2 dataset for ISDA.

Identical to av2_dataset.Av2Dataset but additionally exposes:
  data['target_heading']:  (N_agents, 60) future heading angles in local frame.

The heading data is stored in preprocessed .pt files as `x_angles`
(all 110 steps = 50 hist + 60 future). We extract the future 60 steps
with the same coordinate transform and agent-filter as the base class.

Implementation strategy:
  - call super().process_single_agent() to get the full ag_dict
  - then replicate only the outlier filter (nearest-lane distance check)
    to obtain the exact same agent mask, and apply it to future headings
"""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .av2_dataset import Av2Dataset, collate_fn as _base_collate_fn


class Av2DatasetISDA(Av2Dataset):
    """Av2Dataset extended with future heading targets for ISDA heading loss."""

    def process_single_agent(self, data, idx, step=50):
        """Extend base processing to also return target_heading."""
        ag_dict = super().process_single_agent(data, idx, step=step)

        if self.num_future_steps <= 0:
            ag_dict['target_heading'] = None
            return ag_dict

        # ── Reproduce the same coordinate transform as base class ────────────
        origin = data['x_positions'][idx, step - 1].double()
        theta = data['x_angles'][idx, step - 1].double()
        rotate_mat = torch.tensor(
            [
                [torch.cos(theta), -torch.sin(theta)],
                [torch.sin(theta),  torch.cos(theta)],
            ],
        )

        # ── Same agent selection (radius + valid mask) as base class ─────────
        ag_mask_radius = (
            torch.norm(data['x_positions'][:, step - 1] - origin, dim=-1) < self.radius
        )
        ag_mask_valid = ag_mask_radius & data['x_valid_mask'][:, step - 1]
        ag_mask_valid[idx] = False

        # ── Gather all-step headings for focal + valid others ─────────────────
        st = step - self.num_historical_steps
        ed = step + self.num_future_steps                          # = st + 110
        head_all = data['x_angles'][:, st:ed]                     # (N_raw, 110)
        head_all = torch.cat([head_all[[idx]], head_all[ag_mask_valid]])  # (N, 110)

        valid_all = data['x_valid_mask'][:, st:ed]
        valid_all = torch.cat([valid_all[[idx]], valid_all[ag_mask_valid]])  # (N, 110)

        # Transform to local heading: subtract agent's heading at step-1
        head_all = (head_all - theta.float() + np.pi) % (2 * np.pi) - np.pi

        # ── Gather positions for the outlier filter (same as base class) ─────
        pos = data['x_positions'][:, st:ed]
        pos = torch.cat([pos[[idx]], pos[ag_mask_valid]])          # (N, 110, 2)
        pos[valid_all] = torch.matmul(
            pos[valid_all].double() - origin, rotate_mat
        ).to(torch.float32)

        # ── Outlier filter (identical to base class) ─────────────────────────
        pos_at_hist_end = pos[:, self.num_historical_steps - 1, :2]  # (N, 2)
        l_pos_flat = ag_dict['lane_positions'].reshape(-1, 2)       # (M*L, 2)
        nearest_dist = torch.cdist(
            pos_at_hist_end.unsqueeze(0), l_pos_flat.unsqueeze(0)
        ).squeeze(0).min(dim=1).values                             # (N,)
        outlier_mask = nearest_dist < 5                            # (N,) bool
        outlier_mask[0] = True                                     # always keep focal

        head_all = head_all[outlier_mask]                          # (N_trim, 110)
        valid_all = valid_all[outlier_mask]                        # (N_trim, 110)

        # ── Extract the future 60 steps ───────────────────────────────────────
        future_head = head_all[:, self.num_historical_steps:]       # (N_trim, 60)
        future_valid = valid_all[:, self.num_historical_steps:]     # (N_trim, 60)

        # Zero out invalid / static agents
        attr = ag_dict['x_attr']                                   # (N_trim, ...)
        type_mask = (attr[:, -1] != 3)                             # (N_trim,)
        future_head = torch.where(
            (future_valid & type_mask.unsqueeze(1)),
            future_head,
            torch.zeros_like(future_head),
        )

        ag_dict['target_heading'] = future_head                    # (N_trim, 60)
        return ag_dict


# ────────────────────────────────────────────────────────────────────────────
def collate_fn(seq_batch):
    """Collate extended ISDA batch (adds target_heading padding)."""
    seq_data = _base_collate_fn(seq_batch)

    for i, data in enumerate(seq_data):
        batch = [b[i] for b in seq_batch]
        if batch[0].get('target_heading') is not None:
            data['target_heading'] = pad_sequence(
                [b['target_heading'] for b in batch], batch_first=True
            )
        else:
            data['target_heading'] = None

    return seq_data
