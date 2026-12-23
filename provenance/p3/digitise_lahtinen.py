"""Read MS and SA participations off Lahtinen & Mottonen 2020 (arXiv:2002.12801v3), Fig. 6(a), page 10.   Needs pdftoppm (poppler) and Pillow.

    .venv/bin/python docs/ideas/edge_rule/p3/digitise_lahtinen.py /path/to/2002.12801v3.pdf      # the PDF is not committed

The page is rendered at 600 dpi.  y is calibrated on the plot frame (0 at the bottom line, 3.5e-3 at the top line, as the tick labels show), x on the
tick marks of w = 5 and 10 um (411.5 px per 5 um).  The spline the authors draw passes through the markers, so the value at a marker is the line's
row there, extrapolated by a quadratic from 45 to 160 px either side of the marker (one side only at w = 5 and 20).  The centre of the marker's
bounding box agrees within 0.3 % at w = 10, 15, 20 (at w = 5 the steep line spoils the box).  Printed on 18 December 2026:
    MS 3.112e-3, 1.775e-3, 1.289e-3, 1.056e-3      SA 2.984e-3, 1.680e-3, 1.234e-3, 1.017e-3      (w = 5, 10, 15, 20 um)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def main(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-f", "10", "-l", "10", "-r", "600", "-png", pdf, str(Path(tmp) / "p")], check=True)
        im = np.asarray(Image.open(next(Path(tmp).glob("p*.png"))).convert("RGB")).astype(int)
    H, W, _ = im.shape
    sub = im[int(0.22 * H):int(0.48 * H), int(0.12 * W):int(0.48 * W)]
    dark = sub.sum(2) < 200
    rows = np.where(dark.sum(1) > 0.3 * dark.shape[1])[0]
    groups = np.split(rows, np.where(np.diff(rows) > 3)[0] + 1)
    top, bot = groups[0].mean(), groups[-1].mean()                                           # the frame's top and bottom lines
    legend = [r for r in range(int(top) + 10, int(bot) - 10) if dark[r, 900:1650].sum() > 600]
    lb = max(legend) + 5
    band = dark[int(bot) - 25:int(bot) - 4]
    tc = np.where(band.sum(0) > 10)[0]
    ticks = [g.mean() for g in np.split(tc, np.where(np.diff(tc) > 3)[0] + 1)]
    x5 = min(t for t in ticks if t > 410)
    x10 = min(t for t in ticks if t > x5 + 300)
    xs = {5 + 5 * i: x5 + i * (x10 - x5) for i in range(4)}
    yv = lambda r: 3.5e-3 * (bot - r) / (bot - top)                                                    # noqa: E731
    print(f"frame rows {top:.1f} {bot:.1f}; marker columns {xs}")
    for name, rgb in (("MS", (237, 177, 32)), ("SA", (217, 83, 25))):
        m = np.abs(sub - np.array(rgb)).sum(2) < 70
        m[:lb, 850:1700] = False
        vals = []
        for x, mc in xs.items():
            preds = []
            for side in (-1, 1):
                cs = [c for c in range(int(mc) + side * 45, int(mc) + side * 160, side) if 400 < c < 1680 and m[:, c].any()]
                if len(cs) < 30:
                    continue
                yy = np.array([np.median(np.where(m[:, c])[0]) for c in cs])
                preds.append(np.polyval(np.polyfit(np.array(cs, float) - mc, yy, 2), 0.0))
            vals.append(yv(np.mean(preds)))
        print(name, "  ".join(f"w={x}: {v:.3e}" for x, v in zip(xs, vals)))


if __name__ == "__main__":
    main(sys.argv[1])
