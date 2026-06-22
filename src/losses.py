"""Segmentation losses for flood mapping.

Flood masks are often imbalanced because the flooded area can be a small part
of the scene. The soft Dice loss handles that well because it measures overlap
rather than per pixel accuracy. We combine it with binary cross entropy, which
gives a stable gradient early in training.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss on the positive (flood) class.

    Args:
        logits: raw network outputs of shape (N, 1, H, W).
        targets: binary masks of the same shape.
    """
    probs = torch.sigmoid(logits)
    probs = probs.flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return (1.0 - dice).mean()


def bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, targets)


def combined_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dice_weight: float = 1.0,
    bce_weight: float = 1.0,
) -> torch.Tensor:
    """Weighted sum of Dice and BCE."""
    return dice_weight * dice_loss(logits, targets) + bce_weight * bce_loss(logits, targets)
