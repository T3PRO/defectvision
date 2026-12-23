"""Command line: check pictures, or draw examples."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .detect import Classical, Defect, Detector, Network, inspect
from .surface import KINDS, STYLES, Image, draw

RED = (40, 40, 230)


def marked(image: Image, defects: Sequence[Defect]) -> Image:
    """The picture in color, with a box around each defect."""
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for defect in defects:
        corner = (max(defect.x - 4, 0), max(defect.y - 4, 0))
        other = (defect.x + defect.width + 3, defect.y + defect.height + 3)
        cv2.rectangle(color, corner, other, RED, 1)
    return np.asarray(color, np.uint8)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="defectvision", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("inspect", help="find defects. Exit code 1 if there are any")
    check.add_argument("pictures", nargs="+", type=Path)
    check.add_argument("--method", choices=["network", "classical"], default="network")
    check.add_argument("--save", type=Path, metavar="FOLDER", help="save pictures with boxes")
    samples = commands.add_parser("samples", help="draw one picture of each material and defect")
    samples.add_argument("folder", type=Path)
    samples.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "samples":
        args.folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(args.seed)
        for style in STYLES:
            for kind in ("good", *KINDS):
                path = args.folder / f"{style}-{kind}.png"
                cv2.imwrite(str(path), draw(rng, style, kind).image)
        print(f"{len(STYLES) * (len(KINDS) + 1)} pictures in {args.folder}")
        return 0
    detector: Detector = Network() if args.method == "network" else Classical()
    any_defect = False
    for path in args.pictures:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"defectvision: {path} is not a picture", file=sys.stderr)
            return 2
        try:
            defects = inspect(np.asarray(image, np.uint8), detector)
        except ValueError as error:
            print(f"defectvision: {path}: {error}", file=sys.stderr)
            return 2
        any_defect |= bool(defects)
        print(json.dumps({"picture": str(path), "defects": [asdict(d) for d in defects]}))
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save / path.name), marked(np.asarray(image, np.uint8), defects))
    return int(any_defect)


if __name__ == "__main__":
    raise SystemExit(main())
