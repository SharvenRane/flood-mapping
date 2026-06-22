"""Synthetic SAR style flood imagery.

The physical idea behind SAR flood mapping is simple. Calm open water acts
like a mirror for the radar pulse, so almost nothing scatters back to the
sensor and flooded pixels show up dark. Land and vegetation scatter the pulse
in many directions, so they return a brighter, grainy signal. SAR images also
carry strong multiplicative speckle noise that follows roughly a Gamma
distribution under multilook averaging.

This module builds tiny single channel images that reproduce those traits:
a bright speckled land background with one or more dark, smooth flood blobs.
The matching binary mask marks the flooded pixels. Everything is generated on
the fly with numpy so the tests stay offline and fast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FloodSample:
    """A single synthetic example.

    image: float32 array of shape (1, H, W), backscatter in linear units.
    mask:  float32 array of shape (1, H, W), 1 where flooded, 0 elsewhere.
    """

    image: np.ndarray
    mask: np.ndarray


def _disk_mask(h: int, w: int, cy: float, cx: float, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2


def _apply_speckle(image: np.ndarray, looks: float, rng: np.random.Generator) -> np.ndarray:
    """Multiply by Gamma speckle with unit mean and variance 1/looks.

    Larger ``looks`` means more averaging and therefore less speckle, which is
    how real multilook SAR products reduce noise.
    """
    looks = max(float(looks), 1e-3)
    speckle = rng.gamma(shape=looks, scale=1.0 / looks, size=image.shape)
    return image * speckle


def make_sample(
    size: int = 64,
    n_floods: int = 1,
    land_backscatter: float = 1.0,
    water_backscatter: float = 0.08,
    looks: float = 4.0,
    min_radius_frac: float = 0.12,
    max_radius_frac: float = 0.28,
    rng: np.random.Generator | None = None,
) -> FloodSample:
    """Create one synthetic SAR flood image and its binary mask.

    The land mean backscatter is much higher than the water mean, mirroring the
    real contrast that makes flood detection possible. Speckle is applied to the
    whole scene so the model cannot rely on a noise free signal.
    """
    if rng is None:
        rng = np.random.default_rng()
    if size < 8:
        raise ValueError("size must be at least 8")
    if water_backscatter >= land_backscatter:
        raise ValueError("water backscatter must be lower than land backscatter")

    h = w = size
    clean = np.full((h, w), land_backscatter, dtype=np.float64)
    mask = np.zeros((h, w), dtype=np.float64)

    for _ in range(max(int(n_floods), 0)):
        radius = rng.uniform(min_radius_frac, max_radius_frac) * size
        cy = rng.uniform(radius, h - radius)
        cx = rng.uniform(radius, w - radius)
        blob = _disk_mask(h, w, cy, cx, radius)
        clean[blob] = water_backscatter
        mask[blob] = 1.0

    noisy = _apply_speckle(clean, looks=looks, rng=rng)
    noisy = np.clip(noisy, 0.0, None)

    image = noisy[None, :, :].astype(np.float32)
    mask = mask[None, :, :].astype(np.float32)
    return FloodSample(image=image, mask=mask)


def make_batch(
    batch_size: int = 8,
    size: int = 64,
    n_floods: int = 1,
    seed: int | None = None,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack several samples into (images, masks) arrays.

    images: float32 (N, 1, H, W)
    masks:  float32 (N, 1, H, W)
    """
    rng = np.random.default_rng(seed)
    images = []
    masks = []
    for _ in range(batch_size):
        s = make_sample(size=size, n_floods=n_floods, rng=rng, **kwargs)
        images.append(s.image)
        masks.append(s.mask)
    return np.stack(images, axis=0), np.stack(masks, axis=0)


def normalize(images: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per image standardization in the log domain.

    SAR backscatter is usually viewed in decibels, so we take a log before
    standardizing. This compresses the heavy tail of the speckle and gives the
    network a better conditioned input.
    """
    log_img = np.log(images + eps)
    axes = tuple(range(1, log_img.ndim))
    mean = log_img.mean(axis=axes, keepdims=True)
    std = log_img.std(axis=axes, keepdims=True) + eps
    return ((log_img - mean) / std).astype(np.float32)
