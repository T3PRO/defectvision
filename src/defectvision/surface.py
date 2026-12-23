"""Draws surfaces with and without defects. Every pixel of a defect is known."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Floats = NDArray[np.float32]
SIZE = 128
KINDS = ("scratch", "crack", "dent", "stain")


@dataclass(frozen=True)
class Sample:
    image: Image
    mask: Image
    """255 where the defect is, or 0 everywhere."""
    style: str
    kind: str
    """One of KINDS, or "good"."""
    contrast: float
    """Difference to the surface in grey values."""


def _noise(rng: np.random.Generator, size: int, across: float, down: float) -> Floats:
    noise = rng.normal(0, 1, (size, size)).astype(np.float32)
    soft = np.asarray(cv2.GaussianBlur(noise, (0, 0), sigmaX=across, sigmaY=down), np.float32)
    return np.asarray(soft / soft.std(), np.float32)


def _brushed(rng: np.random.Generator, size: int) -> Floats:
    return 5 * _noise(rng, size, 14, 0.5) + 2 * _noise(rng, size, 0.6, 0.6)


def _cast(rng: np.random.Generator, size: int) -> Floats:
    return 5 * _noise(rng, size, 2.2, 2.2) + 3 * _noise(rng, size, 0.7, 0.7)


def _fabric(rng: np.random.Generator, size: int) -> Floats:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    step = rng.uniform(5, 8)
    weave = np.sin(2 * np.pi * x / step) * np.sin(2 * np.pi * y / step)
    return np.asarray(9 * weave + 3 * _noise(rng, size, 0.7, 0.7), np.float32)


def _wood(rng: np.random.Generator, size: int) -> Floats:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    bend = 6 * _noise(rng, size, 30, 12)
    rings = np.sin(2 * np.pi * (y + bend + 0.08 * x) / rng.uniform(9, 16))
    return np.asarray(8 * rings + 3 * _noise(rng, size, 5, 0.6), np.float32)


STYLES: dict[str, Callable[[np.random.Generator, int], Floats]] = {
    "brushed": _brushed,
    "cast": _cast,
    "fabric": _fabric,
    "wood": _wood,
}
TRAINED = ("brushed", "cast", "fabric")
"""The styles that the network sees in training. Wood is only for the test."""


def _line(rng: np.random.Generator, size: int, wild: float) -> Floats:
    """A line that changes its direction. `wild` is 0 for a straight scratch."""
    canvas = np.zeros((size * 4, size * 4), np.uint8)
    at = rng.uniform(0.2, 0.8, 2) * size
    angle, points = rng.uniform(0, 2 * np.pi), [at]
    for _ in range(int(rng.integers(8, 18))):
        angle += rng.normal(0, 0.05 + wild)
        at = at + 3.2 * np.array([np.cos(angle), np.sin(angle)])
        points.append(at)
    path = np.round(np.array(points) * 4).astype(np.int32)
    cv2.polylines(canvas, [path], False, 255, thickness=int(rng.integers(4, 9)))
    small = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return np.asarray(small / 255, np.float32)


def _spot(rng: np.random.Generator, size: int, radius: float) -> tuple[Floats, float, float]:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = rng.uniform(0.2, 0.8, 2) * size
    angle, flat = rng.uniform(0, np.pi), rng.uniform(0.6, 1)
    a = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
    b = (-(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)) / flat
    return np.asarray(np.hypot(a, b) / radius, np.float32), cx, cy


def _defect(rng: np.random.Generator, size: int, kind: str) -> tuple[Floats, Floats]:
    """The change of brightness from -1 to 1, and where it is from 0 to 1."""
    if kind in ("scratch", "crack"):
        shape = _line(rng, size, 0.0 if kind == "scratch" else 0.55)
        sign = 1.0 if kind == "scratch" and rng.random() < 0.7 else -1.0
        return sign * shape, shape
    if kind == "stain":
        far, _, _ = _spot(rng, size, rng.uniform(6, 13))
        far = far + 0.25 * _noise(rng, size, 3, 3)
        shape = np.clip((1.1 - far) * 3, 0, 1).astype(np.float32)
        return -shape, shape
    # A dent has a bright side and a dark side.
    far, cx, cy = _spot(rng, size, rng.uniform(6, 12))
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    light = rng.uniform(0, 2 * np.pi)
    side = ((x - cx) * np.cos(light) + (y - cy) * np.sin(light)) / 8
    inside = np.exp(-((far * 1.1) ** 4)).astype(np.float32)
    return np.asarray(np.clip(side * 1.4, -1, 1) * inside, np.float32), inside


def draw(
    rng: np.random.Generator,
    style: str,
    kind: str = "good",
    size: int = SIZE,
    camera_noise: float = 0,
) -> Sample:
    base = rng.uniform(95, 160) + STYLES[style](rng, size) * rng.uniform(0.7, 1.3)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size - 0.5
    lamp = rng.uniform(0, 2 * np.pi)
    base = base + rng.uniform(0, 30) * (x * np.cos(lamp) + y * np.sin(lamp))
    mask, contrast = np.zeros((size, size), np.uint8), 0.0
    if kind != "good":
        contrast = float(rng.uniform(12, 45))
        change, place = _defect(rng, size, kind)
        base = base + contrast * change
        mask = np.where(place > 0.35, 255, 0).astype(np.uint8)
    if camera_noise:
        base = base + rng.normal(0, camera_noise, base.shape)
    return Sample(np.clip(base, 0, 255).astype(np.uint8), mask, style, kind, contrast)


def batch(
    seed: int, count: int, styles: tuple[str, ...] = TRAINED, bad: float = 0.5, **more: float
) -> list[Sample]:
    """Half of the parts are good, unless `bad` says something else."""
    rng = np.random.default_rng(seed)
    samples = []
    for n in range(count):
        kind = KINDS[n % len(KINDS)] if rng.random() < bad else "good"
        samples.append(draw(rng, styles[n % len(styles)], kind, camera_noise=more.get("noise", 0)))
    return samples
