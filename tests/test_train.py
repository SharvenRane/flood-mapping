import torch

from src.train import TrainConfig, train_model, SyntheticFloodDataset
from src.metrics import dice_score, water_vs_land_separation


def test_dataset_item_shapes():
    ds = SyntheticFloodDataset(length=4, size=32, seed=0)
    img, mask = ds[0]
    assert img.shape == (1, 32, 32)
    assert mask.shape == (1, 32, 32)
    assert img.dtype == torch.float32


def test_training_reaches_high_dice_and_separation():
    # Train a tiny UNet on synthetic floods and confirm it learns to separate
    # water from land. These thresholds are loose so the test is robust, yet
    # they are far above what an untrained model produces.
    config = TrainConfig(
        epochs=10,
        batch_size=8,
        lr=1e-3,
        train_size=48,
        val_size=16,
        image_size=32,
        base_channels=16,
        seed=0,
    )
    model, metrics = train_model(config)

    assert metrics["dice"] > 0.7, f"dice too low: {metrics['dice']}"
    assert metrics["separation"] > 0.3, f"separation too low: {metrics['separation']}"


def test_trained_beats_untrained_on_separation():
    # Above chance means the trained model separates water from land much better
    # than a randomly initialized one.
    from src.model import UNet
    from src.data import make_sample, normalize
    import numpy as np

    config = TrainConfig(
        epochs=10, batch_size=8, lr=1e-3, train_size=48, val_size=8,
        image_size=32, base_channels=16, seed=1,
    )
    trained, _ = train_model(config)

    torch.manual_seed(123)
    untrained = UNet(in_channels=1, out_channels=1, base_channels=16)

    rng = np.random.default_rng(999)
    trained_sep = []
    untrained_sep = []
    for _ in range(8):
        s = make_sample(size=32, rng=rng)
        x = torch.from_numpy(normalize(s.image[None])[0]).unsqueeze(0)
        target = torch.from_numpy(s.mask)
        trained.eval()
        untrained.eval()
        with torch.no_grad():
            tp = torch.sigmoid(trained(x))[0]
            up = torch.sigmoid(untrained(x))[0]
        trained_sep.append(water_vs_land_separation(tp, target))
        untrained_sep.append(water_vs_land_separation(up, target))

    assert np.mean(trained_sep) > np.mean(untrained_sep) + 0.2
