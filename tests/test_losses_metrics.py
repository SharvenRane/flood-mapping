import torch

from src.losses import dice_loss, bce_loss, combined_loss
from src.metrics import dice_score, iou_score, pixel_accuracy, water_vs_land_separation


def test_dice_loss_zero_for_perfect_prediction():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1.0
    # Large positive logits inside the target, large negative outside.
    logits = (target * 2.0 - 1.0) * 20.0
    loss = dice_loss(logits, target)
    assert loss.item() < 1e-2


def test_dice_loss_high_for_inverted_prediction():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1.0
    logits = (target * 2.0 - 1.0) * -20.0  # inverted
    loss = dice_loss(logits, target)
    assert loss.item() > 0.9


def test_bce_loss_nonnegative():
    logits = torch.randn(2, 1, 8, 8)
    target = (torch.randn(2, 1, 8, 8) > 0).float()
    assert bce_loss(logits, target).item() >= 0.0


def test_combined_loss_is_sum():
    logits = torch.randn(2, 1, 8, 8)
    target = (torch.randn(2, 1, 8, 8) > 0).float()
    expected = dice_loss(logits, target) + bce_loss(logits, target)
    got = combined_loss(logits, target, dice_weight=1.0, bce_weight=1.0)
    assert torch.allclose(got, expected)


def test_dice_score_perfect_overlap():
    target = torch.zeros(1, 8, 8)
    target[:, 2:6, 2:6] = 1.0
    assert dice_score(target, target) > 0.99


def test_dice_score_no_overlap():
    a = torch.zeros(8, 8)
    a[0:3, 0:3] = 1.0
    b = torch.zeros(8, 8)
    b[5:8, 5:8] = 1.0
    assert dice_score(a, b) < 1e-3


def test_dice_score_empty_empty_is_one():
    a = torch.zeros(8, 8)
    assert dice_score(a, a) == 1.0


def test_iou_bounds():
    target = torch.zeros(8, 8)
    target[2:6, 2:6] = 1.0
    assert 0.99 < iou_score(target, target) <= 1.0


def test_pixel_accuracy_perfect():
    target = torch.zeros(8, 8)
    target[2:6, 2:6] = 1.0
    assert pixel_accuracy(target, target) == 1.0


def test_separation_positive_when_water_scores_higher():
    target = torch.zeros(8, 8)
    target[2:6, 2:6] = 1.0
    probs = torch.full((8, 8), 0.1)
    probs[2:6, 2:6] = 0.9
    sep = water_vs_land_separation(probs, target)
    assert sep > 0.5
