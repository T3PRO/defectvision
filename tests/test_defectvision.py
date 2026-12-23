import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from defectvision import Classical, Detector, Network, inspect
from defectvision.cli import main
from defectvision.detect import prepare
from defectvision.surface import KINDS, STYLES, TRAINED, batch, draw


@pytest.fixture(scope="module", params=["classical", "network"])
def way(request: Any) -> Detector:
    return Classical() if request.param == "classical" else Network()


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("kind", KINDS)
def test_the_mask_is_where_the_picture_changes(style: str, kind: str) -> None:
    sample = draw(np.random.default_rng(3), style, kind)
    assert sample.image.shape == sample.mask.shape == (128, 128)
    assert 5 < (sample.mask > 0).sum() < 1500
    # Two pictures from the same seed differ only in the defect and what is drawn after it.
    same = draw(np.random.default_rng(3), style, kind)
    assert np.array_equal(sample.image, same.image)


def test_good_parts_have_no_mask() -> None:
    samples = batch(1, 200)
    good = [s for s in samples if s.kind == "good"]
    assert 70 < len(good) < 130
    assert not any(s.mask.any() for s in good)
    assert {s.style for s in samples} == set(TRAINED)


def test_an_easy_defect(way: Detector) -> None:
    image = draw(np.random.default_rng(8), "cast").image.copy()
    cv2.line(image, (30, 40), (70, 60), 230, 2)
    first, *others = inspect(image, way)
    assert others == []
    assert abs(first.x - 30) <= 5
    assert abs(first.y - 40) <= 5
    assert 35 <= first.width <= 55


def test_few_false_alarms_and_most_defects(way: Detector) -> None:
    good, bad = batch(50, 200, bad=0), batch(51, 120, bad=1)
    # The limit is 1 of 100. With 200 pictures, 7 or more would be very unlikely.
    assert sum(bool(inspect(s.image, way)) for s in good) <= 6
    found = sum(bool(inspect(s.image, way)) for s in bad) / len(bad)
    assert found > (0.4 if way.name == "classical" else 0.8)


def test_other_sizes(way: Detector) -> None:
    image = draw(np.random.default_rng(9), "brushed", size=203).image[:101, :].copy()
    assert way.strange(image).shape == (101, 203)
    cv2.circle(image, (150, 50), 6, 20, -1)
    best = inspect(image, way)[0]
    assert best.x <= 150 <= best.x + best.width


def test_a_brighter_lamp_changes_nothing_for_the_network() -> None:
    image = draw(np.random.default_rng(9), "cast", "stain").image
    assert np.allclose(prepare(image), prepare((image + 40).astype(np.uint8)), atol=1e-4)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((128, 128, 3), np.uint8),
        np.zeros((128, 128), np.float32),
        np.zeros((8, 128), np.uint8),
    ],
)
def test_wrong_input(image: Any) -> None:
    with pytest.raises(ValueError, match="grey"):
        inspect(image, Classical())


def test_a_flat_picture_is_fine(way: Detector) -> None:
    assert inspect(np.full((64, 64), 120, np.uint8), way) == []


def test_cli(tmp_path: Path, capsys: Any) -> None:
    folder = tmp_path / "pictures"
    assert main(["samples", str(folder)]) == 0
    assert len(list(folder.glob("*.png"))) == 20
    capsys.readouterr()
    image = draw(np.random.default_rng(8), "cast").image.copy()
    clean, bad = str(folder / "clean.png"), str(folder / "bad.png")
    cv2.imwrite(clean, image)
    cv2.line(image, (30, 40), (70, 60), 230, 2)
    cv2.imwrite(bad, image)
    assert main(["inspect", clean]) == 0
    assert json.loads(capsys.readouterr().out)["defects"] == []
    for method in ("network", "classical"):
        out = tmp_path / method
        assert main(["inspect", clean, bad, "--method", method, "--save", str(out)]) == 1
        assert len(json.loads(capsys.readouterr().out.splitlines()[1])["defects"]) == 1
        saved = cv2.imread(str(out / "bad.png"))
        assert saved is not None and saved.shape == (128, 128, 3)
    text = tmp_path / "a.txt"
    text.write_text("no picture")
    assert main(["inspect", str(text)]) == 2
    cv2.imwrite(clean, np.zeros((8, 8), np.uint8))
    assert main(["inspect", clean]) == 2
