"""Training loop for the flood UNet on synthetic SAR data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from . import data as data_mod
from .losses import combined_loss
from .metrics import dice_score, water_vs_land_separation
from .model import UNet


class SyntheticFloodDataset(Dataset):
    """Generates synthetic SAR flood samples on the fly.

    A fixed seed makes the set reproducible while still drawing distinct flood
    shapes for every index.
    """

    def __init__(self, length: int = 64, size: int = 64, n_floods: int = 1, seed: int = 0):
        self.length = length
        self.size = size
        self.n_floods = n_floods
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx)
        sample = data_mod.make_sample(size=self.size, n_floods=self.n_floods, rng=rng)
        image = data_mod.normalize(sample.image[None])[0]  # normalize expects a batch axis
        return torch.from_numpy(image), torch.from_numpy(sample.mask)


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 8
    lr: float = 1e-3
    train_size: int = 64
    val_size: int = 16
    image_size: int = 64
    base_channels: int = 16
    seed: int = 0
    device: str = "cpu"


def train_model(config: TrainConfig | None = None, verbose: bool = False):
    """Train a UNet and return the model plus a dict of final validation metrics."""
    if config is None:
        config = TrainConfig()

    torch.manual_seed(config.seed)
    device = torch.device(config.device)

    train_ds = SyntheticFloodDataset(
        length=config.train_size, size=config.image_size, seed=config.seed
    )
    val_ds = SyntheticFloodDataset(
        length=config.val_size, size=config.image_size, seed=config.seed + 10_000
    )
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    model = UNet(in_channels=1, out_channels=1, base_channels=config.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = combined_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
        if verbose:
            print(f"epoch {epoch + 1}/{config.epochs}  loss {running / len(train_ds):.4f}")

    metrics = evaluate(model, val_loader, device)
    return model, metrics


@torch.no_grad()
def evaluate(model: UNet, loader: DataLoader, device: torch.device | str = "cpu") -> dict:
    """Compute mean Dice and mean water versus land separation over a loader."""
    device = torch.device(device)
    model.eval()
    dice_vals = []
    sep_vals = []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        for i in range(images.size(0)):
            dice_vals.append(dice_score(preds[i], masks[i]))
            sep_vals.append(water_vs_land_separation(probs[i], masks[i]))
    return {
        "dice": float(np.mean(dice_vals)),
        "separation": float(np.mean(sep_vals)),
    }
