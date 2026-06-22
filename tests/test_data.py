import numpy as np

from src import data as data_mod


def test_sample_shapes_and_dtypes():
    s = data_mod.make_sample(size=64, rng=np.random.default_rng(0))
    assert s.image.shape == (1, 64, 64)
    assert s.mask.shape == (1, 64, 64)
    assert s.image.dtype == np.float32
    assert s.mask.dtype == np.float32


def test_mask_is_binary():
    s = data_mod.make_sample(size=48, rng=np.random.default_rng(1))
    uniq = np.unique(s.mask)
    assert set(uniq.tolist()).issubset({0.0, 1.0})


def test_flood_region_present_and_partial():
    # Exactly one flood blob should cover some but not all of the scene.
    s = data_mod.make_sample(size=64, n_floods=1, rng=np.random.default_rng(2))
    frac = s.mask.mean()
    assert 0.0 < frac < 1.0


def test_no_flood_when_zero_blobs():
    s = data_mod.make_sample(size=32, n_floods=0, rng=np.random.default_rng(3))
    assert s.mask.sum() == 0.0


def test_water_is_darker_than_land_on_average():
    # The defining SAR property: averaged over speckle, flooded pixels return
    # less backscatter than land. Average over many samples to beat the noise.
    water_means = []
    land_means = []
    rng = np.random.default_rng(4)
    for _ in range(20):
        s = data_mod.make_sample(size=64, rng=rng)
        img = s.image[0]
        mask = s.mask[0]
        water_means.append(img[mask >= 0.5].mean())
        land_means.append(img[mask < 0.5].mean())
    assert np.mean(water_means) < np.mean(land_means)


def test_more_looks_reduce_speckle():
    # Higher look count means more averaging and therefore lower relative noise
    # over a uniform land scene.
    def rel_std(looks):
        rng = np.random.default_rng(7)
        s = data_mod.make_sample(size=64, n_floods=0, looks=looks, rng=rng)
        img = s.image[0]
        return img.std() / (img.mean() + 1e-8)

    assert rel_std(looks=16.0) < rel_std(looks=1.0)


def test_make_batch_shapes():
    images, masks = data_mod.make_batch(batch_size=5, size=32, seed=0)
    assert images.shape == (5, 1, 32, 32)
    assert masks.shape == (5, 1, 32, 32)


def test_batch_is_reproducible_with_seed():
    a_img, a_mask = data_mod.make_batch(batch_size=3, size=32, seed=42)
    b_img, b_mask = data_mod.make_batch(batch_size=3, size=32, seed=42)
    assert np.array_equal(a_img, b_img)
    assert np.array_equal(a_mask, b_mask)


def test_normalize_is_standardized_per_image():
    images, _ = data_mod.make_batch(batch_size=4, size=32, seed=1)
    norm = data_mod.normalize(images)
    assert norm.dtype == np.float32
    for i in range(norm.shape[0]):
        assert abs(norm[i].mean()) < 1e-3
        assert abs(norm[i].std() - 1.0) < 1e-2


def test_invalid_contrast_raises():
    try:
        data_mod.make_sample(land_backscatter=0.5, water_backscatter=0.9)
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid contrast")
