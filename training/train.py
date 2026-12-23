"""Trains the network and chooses the settings of both ways. About six minutes on a laptop.

uv sync --all-extras
uv run python training/train.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from defectvision.detect import Classical, Network, prepare, score
from defectvision.surface import batch

HERE = Path(__file__).parent.parent
MODEL = HERE / "src" / "defectvision" / "model"
FALSE_ALARMS = 0.01


def block(inside: int, outside: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inside, outside, 3, padding=1, bias=False), nn.BatchNorm2d(outside), nn.ReLU(),
        nn.Conv2d(outside, outside, 3, padding=1, bias=False), nn.BatchNorm2d(outside), nn.ReLU(),
    )  # fmt: skip


class UNet(nn.Module):
    """Looks at the picture in three sizes. About 30,000 numbers."""

    def __init__(self, c: int = 8) -> None:
        super().__init__()
        self.a, self.b, self.c = block(1, c), block(c, 2 * c), block(2 * c, 4 * c)
        self.up_b, self.up_a = block(6 * c, 2 * c), block(3 * c, c)
        self.out = nn.Conv2d(c, 1, 1)
        self.down = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.a(x)
        b = self.b(self.down(a))
        c = self.c(self.down(b))
        b = self.up_b(torch.cat([self.up(c), b], 1))
        return self.out(self.up_a(torch.cat([self.up(b), a], 1)))


def loss(guess: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    # Defects are 1% of the pixels. Dice compares the areas, so "no defect anywhere" is no way out.
    pixels = nn.functional.binary_cross_entropy_with_logits(guess, truth)
    p = guess.sigmoid()
    dice = 1 - (2 * (p * truth).sum() + 1) / (p.sum() + truth.sum() + 1)
    return pixels + dice


def noisy(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Half of the pictures come from a worse camera."""
    strength = rng.uniform(0, 6) if rng.random() < 0.5 else 0
    return np.clip(image + rng.normal(0, 1, image.shape) * strength, 0, 255).astype(np.uint8)


def train(count: int = 2000, epochs: int = 9, size: int = 20) -> UNet:
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    samples = batch(1, count)
    images = torch.from_numpy(np.stack([prepare(noisy(s.image, rng)) for s in samples]))[:, None]
    masks = torch.from_numpy(np.stack([s.mask for s in samples]).astype(np.float32) / 255)[:, None]
    net = UNet().train()
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters")
    steps = epochs * (count // size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, 8e-3, total_steps=steps)
    started = time.perf_counter()
    for epoch in range(epochs):
        order, total = rng.permutation(count), 0.0
        for n in range(count // size):
            chosen = torch.from_numpy(order[n * size : (n + 1) * size])
            x, y = images[chosen], masks[chosen]
            for axis in (2, 3):
                if rng.random() < 0.5:
                    x, y = x.flip(axis), y.flip(axis)
            value = loss(net(x), y)
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
            plan.step()
            total += value.item()
        spent = time.perf_counter() - started
        print(f"epoch {epoch + 1:2}: loss {total / (count // size):.3f}, {spent:.0f} s", flush=True)
    return net.eval()


def main() -> None:
    net = train()
    MODEL.mkdir(exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            net, (torch.zeros(1, 1, 128, 128),), MODEL / "network.onnx",
            input_names=["image"], output_names=["strange"], dynamo=False,
            dynamic_axes={"image": {2: "h", 3: "w"}, "strange": {2: "h", 3: "w"}},
        )  # fmt: skip
    good = [s.image for s in batch(2, 1500, bad=0)]
    bad = [s.image for s in batch(3, 300, bad=1)]
    # Both ways may raise a false alarm for 1 of 100 good parts. That makes them comparable.
    limits, best = {}, (0.0, Classical(threshold=0))
    for around in (11, 21, 31, 41):
        for soft in (0.8, 1.5, 2.5):
            way = Classical(around, soft, threshold=0)
            limit = float(np.quantile([score(way.strange(i)) for i in good], 1 - FALSE_ALARMS))
            found = float(np.mean([score(way.strange(i)) > limit for i in bad]))
            if found > best[0]:
                best, limits["classical"] = (found, way), round(limit, 3)
    print(f"classical: around={best[1].around}, soft={best[1].soft}, finds {best[0]:.0%}")
    network = Network(threshold=0)
    values = [score(network.strange(i)) for i in good]
    limits["network"] = round(float(np.quantile(values, 1 - FALSE_ALARMS)), 3)
    (MODEL / "thresholds.json").write_text(json.dumps(limits, indent=1) + "\n")
    print(limits)


if __name__ == "__main__":
    main()
