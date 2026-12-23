"""Two ways to find defects. Both make a map of "how strange is this pixel", from 0 upwards.

Each way smooths its own map if it needs to. An earlier version smoothed both maps in the same way.
That made lines of one or two pixels weaker, and the network missed 9 of 10 scratches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, Protocol

import cv2
import numpy as np

from .surface import Floats, Image


@dataclass(frozen=True)
class Defect:
    x: int
    y: int
    width: int
    height: int
    area: int
    score: float


class Detector(Protocol):
    name: str
    threshold: float

    def strange(self, image: Image) -> Floats: ...


def _limits() -> dict[str, float]:
    text = files("defectvision").joinpath("model/thresholds.json").read_text("utf-8")
    found: dict[str, float] = json.loads(text)
    return found


class Classical:
    """No training: how far is a pixel from its surroundings, compared to the normal noise?

    The two sizes were chosen with the validation pictures, see training/train.py.
    """

    name = "classical"

    def __init__(self, around: int = 21, soft: float = 1.5, threshold: float | None = None) -> None:
        self.around, self.soft = around, soft
        self.threshold = _limits()[self.name] if threshold is None else threshold

    def strange(self, image: Image) -> Floats:
        # The median ignores thin lines and small spots, so it shows the surface without them.
        rest = image.astype(np.float32) - cv2.medianBlur(image, self.around)
        rest = np.asarray(cv2.GaussianBlur(rest, (0, 0), self.soft), np.float32)
        middle = np.median(rest)
        # 1.4826 x the median deviation is the standard deviation, but defects do not disturb it.
        spread = 1.4826 * np.median(np.abs(rest - middle)) + 1e-3
        # A single strange pixel is only noise.
        return np.asarray(cv2.blur(np.abs(rest - middle) / spread, (3, 3)), np.float32)


class Network:
    """A small U-Net, in ONNX format. PyTorch is only needed for the training."""

    name = "network"

    def __init__(self, threshold: float | None = None, model: bytes | None = None) -> None:
        import onnxruntime

        data = model or files("defectvision").joinpath("model/network.onnx").read_bytes()
        self._run: Any = onnxruntime.InferenceSession(data, providers=["CPUExecutionProvider"])
        self.threshold = _limits()[self.name] if threshold is None else threshold

    def strange(self, image: Image) -> Floats:
        height, width = image.shape
        # The network halves the picture twice, so the sides must be multiples of 4.
        padded = cv2.copyMakeBorder(image, 0, -height % 4, 0, -width % 4, cv2.BORDER_REFLECT_101)
        (out,) = self._run.run(None, {"image": prepare(padded)[None, None]})
        # The raw output and not a probability: 0.999 and 0.99999 look the same after rounding, but
        # the limit for false alarms is somewhere between them.
        return np.asarray(np.maximum(out[0, 0, :height, :width], 0), np.float32)


def prepare(image: Image) -> Floats:
    """Brightness and contrast of the lamp should not matter."""
    values = image.astype(np.float32)
    return np.asarray((values - values.mean()) / (values.std() + 5), np.float32)


def score(strange: Floats) -> float:
    """One number for the whole picture."""
    return float(strange.max())


def inspect(image: Image, detector: Detector) -> list[Defect]:
    """The defects, the strongest first. The picture must be grey."""
    if image.ndim != 2 or image.dtype != np.uint8 or min(image.shape) < 32:
        raise ValueError("a grey picture with at least 32 x 32 pixels is needed")
    strange = detector.strange(image)
    # The edge of a defect is weaker than its middle, so it grows down to 60% of the limit.
    wide = (strange > 0.6 * detector.threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    found = []
    for n in range(1, count):
        best = float(strange[labels == n].max())
        if best > detector.threshold:
            x, y, width, height, area = (int(value) for value in stats[n])
            found.append(Defect(x, y, width, height, area, round(best, 3)))
    return sorted(found, key=lambda defect: -defect.score)
