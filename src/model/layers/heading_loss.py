"""
Heading-related loss functions for ISDA.
Von Mises NLL + Laplace NLL helpers.
"""
import math
import torch
import torch.nn.functional as F


def log_I0(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(I0(x)).
    I0 = modified Bessel function of the first kind, order 0.
    For x >= 12 use asymptotic: log I0(x) ≈ x - 0.5*log(2*pi*x).
    For x < 12 use torch.special.i0 directly.
    """
    x_safe = x.clamp(min=1e-8)
    # Direct computation (safe for small x)
    small_branch = torch.log(torch.special.i0(x_safe.clamp(max=12.0)))
    # Asymptotic (numerically stable for large x)
    large_branch = x_safe - 0.5 * torch.log(2.0 * math.pi * x_safe)
    return torch.where(x < 12.0, small_branch, large_branch)


def von_mises_nll(pred_heading: torch.Tensor,
                  gt_heading: torch.Tensor,
                  concentration: torch.Tensor) -> torch.Tensor:
    """Von Mises NLL: -kappa * cos(theta_gt - theta_pred) + log(I0(kappa)).

    Args:
        pred_heading: predicted heading in radians, arbitrary shape (...)
        gt_heading:   ground-truth heading, same shape
        concentration: kappa (positive), same shape
    Returns:
        nll of same shape as inputs
    """
    nll = -concentration * torch.cos(gt_heading - pred_heading) + math.log(2.0 * math.pi) + log_I0(concentration)
    return nll


def laplace_nll(pred_pos: torch.Tensor,
                gt_pos: torch.Tensor,
                scale: torch.Tensor) -> torch.Tensor:
    """Laplace NLL: log(2*sigma) + |y - yhat| / sigma, summed over x and y.

    Args:
        pred_pos: (..., 2)
        gt_pos:   (..., 2)
        scale:    (..., 2) positive
    Returns:
        nll: (...) summed over the 2 spatial dims
    """
    scale = scale.clone()
    with torch.no_grad():
        scale.clamp_(min=1e-6)
    nll_x = torch.log(2.0 * scale[..., 0]) + torch.abs(gt_pos[..., 0] - pred_pos[..., 0]) / scale[..., 0]
    nll_y = torch.log(2.0 * scale[..., 1]) + torch.abs(gt_pos[..., 1] - pred_pos[..., 1]) / scale[..., 1]
    return nll_x + nll_y
