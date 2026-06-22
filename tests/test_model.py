import torch

from src.model import UNet, count_parameters


def test_forward_preserves_spatial_shape():
    model = UNet(in_channels=1, out_channels=1, base_channels=8)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    assert y.shape == (2, 1, 64, 64)


def test_forward_handles_non_64_size():
    # Two downsampling stages need a size divisible by 4.
    model = UNet(base_channels=8)
    x = torch.randn(1, 1, 32, 32)
    assert model(x).shape == (1, 1, 32, 32)


def test_predict_returns_binary_mask():
    model = UNet(base_channels=8)
    x = torch.randn(2, 1, 32, 32)
    pred = model.predict(x)
    assert pred.shape == (2, 1, 32, 32)
    uniq = torch.unique(pred)
    assert torch.all((uniq == 0.0) | (uniq == 1.0))


def test_parameters_are_trainable():
    model = UNet(base_channels=8)
    n = count_parameters(model)
    assert n > 0


def test_gradients_flow():
    model = UNet(base_channels=8)
    x = torch.randn(1, 1, 32, 32)
    out = model(x).sum()
    out.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.any(g != 0) for g in grads)
