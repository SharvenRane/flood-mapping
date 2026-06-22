# flood-mapping

Flood extent segmentation from SAR style imagery with a small UNet. The project
generates its own synthetic radar scenes, trains a compact UNet to label the
flooded pixels, and checks the result with overlap metrics. Everything runs on
CPU in a few seconds and needs no downloads or API keys.

## Why SAR for floods

Synthetic aperture radar is the workhorse for flood mapping because it sees
through clouds and works day or night, which optical satellites cannot do
during a storm. The physics that makes it useful is straightforward. Calm open
water reflects the radar pulse away from the sensor like a mirror, so flooded
pixels come back dark. Land and vegetation scatter the pulse in many
directions, so they come back brighter and grainy. SAR images also carry strong
multiplicative speckle noise. A flood detector has to find the dark, smooth
water regions inside that noisy land background.

## What this repo builds

The synthetic generator in `src/data.py` reproduces those traits. It paints a
bright land background, drops one or more dark smooth blobs to stand in for
flood water, then multiplies the whole scene by Gamma distributed speckle. The
number of looks controls how much the speckle is averaged down, just as it does
in real multilook products. Each image ships with a binary mask that marks the
flooded pixels.

The model in `src/model.py` is a real UNet kept small for speed. It has an
encoder with two downsampling stages, a bottleneck, and a decoder that
upsamples back while concatenating the matching skip connections. The output is
a single logit map for the flood class. The training setup uses a combination
of soft Dice loss and binary cross entropy, which is a common and stable choice
when the flooded area is a small fraction of the scene.

## Layout

```
src/
  data.py      synthetic SAR flood scenes and speckle model
  model.py     compact UNet
  losses.py    soft Dice, BCE, and their combination
  metrics.py   Dice, IoU, pixel accuracy, water versus land separation
  train.py     dataset, training loop, evaluation
tests/         pytest behavior and property checks
```

## Running

Install the dependencies and run the test suite:

```
pip install -r requirements.txt
pytest tests/ -q
```

To train a model and print its validation metrics:

```python
from src.train import TrainConfig, train_model

model, metrics = train_model(TrainConfig(epochs=10, image_size=32))
print(metrics)
```

## What the tests check

The tests are property and behavior checks rather than fixed golden numbers.
They confirm that water is darker than land on average once you look past the
speckle, that more looks reduce the relative noise, that the UNet preserves
spatial shape and passes gradients, and that the Dice and separation metrics
behave correctly on hand built masks. The integration test trains the UNet on
synthetic floods and asserts that validation Dice clears 0.7 and that the model
scores flooded pixels well above dry land.

## A real run

On one local CPU run of `train_model` with a 32 by 32 image size, 16 base
channels, and 10 epochs, the model held about 117k parameters and reached a
validation Dice near 0.98 with a water versus land probability separation near
0.76. Your numbers will move a little with the random seed, but the model
reliably learns to pull the dark water out of the speckled land.
