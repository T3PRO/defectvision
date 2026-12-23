"""Compares both ways on new pictures, on a new material and with a worse camera.

uv run python evals/run.py        # about a minute
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from defectvision import Classical, Detector, Network, inspect
from defectvision.surface import KINDS, Sample, batch

HERE = Path(__file__).parent


def interval(hits: int, of: int) -> str:
    """The share, with the range that is likely for this many pictures (Wilson, 95%)."""
    share, z = hits / of, 1.96
    middle = (share + z * z / (2 * of)) / (1 + z * z / of)
    half = z * math.sqrt(share * (1 - share) / of + z * z / (4 * of * of)) / (1 + z * z / of)
    return f"{share:.0%} ({max(middle - half, 0):.0%} to {min(middle + half, 1):.0%})"


def at_the_right_place(sample: Sample, detector: Detector) -> bool:
    """A box counts only if it touches the defect."""
    real = cv2.dilate(sample.mask, np.ones((5, 5), np.uint8))
    return any(
        real[d.y : d.y + d.height, d.x : d.x + d.width].any()
        for d in inspect(sample.image, detector)
    )


def main() -> None:
    sets = {
        "New pictures": batch(100, 1600),
        "New material (wood)": batch(101, 800, styles=("wood",)),
        "Noisy camera": batch(102, 800, noise=9),
    }
    result: dict[str, dict[str, object]] = {}
    print("| Test | Way | Defects found | False alarms on good parts |\n|---|---|---|---|")
    for title, samples in sets.items():
        good = [s for s in samples if s.kind == "good"]
        bad = [s for s in samples if s.kind != "good"]
        for way in (Classical(), Network()):
            hits = [at_the_right_place(s, way) for s in bad]
            alarms = sum(bool(inspect(s.image, way)) for s in good)
            cells = interval(sum(hits), len(bad)), interval(alarms, len(good))
            print(f"| {title} | {way.name} | {cells[0]} | {cells[1]} |", flush=True)
            row: dict[str, object] = {"found": sum(hits), "bad": len(bad)}
            row |= {"false alarms": alarms, "good": len(good)}
            if title == "New pictures":
                pairs = list(zip(bad, hits, strict=True))
                row["by kind"] = {
                    k: round(float(np.mean([h for s, h in pairs if s.kind == k])), 3) for k in KINDS
                }
                row["by contrast"] = {
                    f"{low} to {low + 11}": round(
                        float(np.mean([h for s, h in pairs if low <= s.contrast < low + 11])), 3
                    )
                    for low in (12, 23, 34)
                }
            result[f"{title}, {way.name}"] = row
    for part in ("by kind", "by contrast"):
        rows = [result[f"New pictures, {way}"][part] for way in ("classical", "network")]
        assert isinstance(rows[0], dict) and isinstance(rows[1], dict)
        print(f"\n| {part} | classical | network |\n|---|---|---|")
        for key in rows[0]:
            print(f"| {key} | {rows[0][key]:.0%} | {rows[1][key]:.0%} |")
    image = batch(5, 1)[0].image
    print()
    for way in (Classical(), Network()):
        times = []
        for _ in range(200):
            started = time.perf_counter()
            inspect(image, way)
            times.append(1000 * (time.perf_counter() - started))
        print(f"{way.name}: {sorted(times)[100]:.1f} ms for a picture with 128 x 128 pixels")
    (HERE / "results" / "test.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
