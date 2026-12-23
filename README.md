# defectvision

Finds scratches, cracks, dents and stains on surfaces. Two ways, one fair comparison: classical image
processing without any training, against a small neural network with 30,000 parameters.

![Four materials with defects. The network drew a box around three of them and missed the weak dent on wood](docs/example.png)

The fourth one, a weak dent on wood, was missed. The pictures were not chosen by result.

**All pictures are drawn by a program.** No real part was photographed. This project shows how to
build and test such a system. It does not show that this model works in your factory.

## Try it

The trained network (120 KB) is included. No GPU is needed.

```bash
uv sync
uv run defectvision samples pictures/
uv run defectvision inspect pictures/*.png --save marked/
uv run defectvision inspect pictures/*.png --method classical
```

The exit code is 1 if there is a defect, so a script can sort the parts.

## Results

Both ways got the same rule: at most 1 false alarm in 100 good parts. The limits were set with other
pictures than the ones in this table. In brackets: the range that is likely for this many pictures.

| Test | Way | Defects found | False alarms on good parts |
|---|---|---|---|
| New pictures | classical | 60% (57% to 64%) | 1% (0% to 2%) |
| New pictures | network | **84%** (81% to 86%) | 1% (0% to 2%) |
| New material (wood) | classical | 11% (8% to 14%) | 0% (0% to 1%) |
| New material (wood) | network | **84%** (80% to 87%) | 1% (0% to 3%) |
| Noisy camera | classical | 45% (40% to 50%) | 1% (0% to 2%) |
| Noisy camera | network | **71%** (66% to 75%) | 1% (1% to 3%) |

A box counts only if it touches the defect.

| Found, by kind | classical | network |
|---|---|---|
| scratch | 56% | 81% |
| crack | 44% | 90% |
| dent | 57% | 66% |
| stain | 84% | 98% |

| Found, by strength (steps of gray, of 255) | classical | network |
|---|---|---|
| 12 to 23 | 34% | 63% |
| 23 to 34 | 66% | 93% |
| 34 to 45 | 83% | 97% |

For a picture with 128 x 128 pixels, the classical way needs 1 ms and the network 3 ms, on a CPU.

**The noisy camera was a problem first.** The network was trained with clean pictures, and it called 18% of
the good noisy parts defective. After training with some noise, it is 1%. I saw this problem in this
test and then measured with the same pictures again, so that row is a little too friendly.

## The bug that was more important than the network

The first version of the network found 9% of the scratches. I could have trained longer or made it
bigger. The real problem was one line after the network: I took the mean of 3 x 3 pixels, to ignore
single strange pixels. A scratch is one or two pixels wide, so the mean removed it.

With the same network and without this mean, it found 87% of the scratches of the validation set. Look
at each kind of mistake before you train again.

## How it works

**Classical:** a median filter shows the surface without small things. What is far from it, compared to
the normal noise of this picture, is strange. Its two settings were chosen on validation pictures, so
that the comparison is fair.

**Network:** a small U-Net gives a value for each pixel. It was trained with 2,000 pictures on a laptop
CPU. The program that uses it needs only ONNX Runtime and not PyTorch.

**Test on purpose with something new:** wood was never in the training. The noise of the "noisy
camera" is stronger than any noise in the training.

## Limits

- Drawn pictures are easier than real ones. Real parts have edges, holes, reflections and dirt.
- The defects are 8 to 60 pixels long. Much smaller or bigger ones were not tested.
- For real use, you need pictures of your own parts, a new training and new limits. `training/train.py`
  shows the steps.
- Weak defects are missed. In the drawings, the exact strength is known, see the table above.

## Development

```bash
uv run pytest
uv run python evals/run.py                              # the tables above
uv sync --all-extras && uv run python training/train.py  # train again, about six minutes
```

30 tests, `mypy --strict`. MIT license.
