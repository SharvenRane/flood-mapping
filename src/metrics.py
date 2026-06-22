"""Evaluation metrics for flood segmentation."""

from __future__ import annotations

import torch


def _binarize(x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (x >= threshold).float()


def dice_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Dice overlap coefficient between a predicted mask and a target mask.

    Both inputs are treated as binary. If neither contains positives the score
    is defined as 1.0 because the empty prediction perfectly matches the empty
    target.
    """
    pred = _binarize(pred).flatten()
    target = _binarize(target).flatten()
    intersection = (pred * target).sum()
    denom = pred.sum() + target.sum()
    if denom.item() == 0.0:
        return 1.0
    return ((2.0 * intersection + eps) / (denom + eps)).item()


def iou_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Intersection over union for the positive class."""
    pred = _binarize(pred).flatten()
    target = _binarize(target).flatten()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    if union.item() == 0.0:
        return 1.0
    return ((intersection + eps) / (union + eps)).item()


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = _binarize(pred).flatten()
    target = _binarize(target).flatten()
    return (pred == target).float().mean().item()


def water_vs_land_separation(probs: torch.Tensor, target: torch.Tensor) -> float:
    """Mean predicted flood probability on water minus that on land.

    A value well above zero means the model assigns higher flood probability to
    truly flooded pixels than to dry land, which is the basic above chance
    behavior we want. Inputs are probabilities in [0, 1].
    """
    target = target.flatten()
    probs = probs.flatten()
    water = probs[target >= 0.5]
    land = probs[target < 0.5]
    if water.numel() == 0 or land.numel() == 0:
        return 0.0
    return (water.mean() - land.mean()).item()
