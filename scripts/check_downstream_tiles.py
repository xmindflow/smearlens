#!/usr/bin/env python
"""Recompute the probe columns of downstream_tiles.parquet from the slide images and weights/cell_probes.npz.

Every tile is a 38.64 µm square read from the full-resolution level, resized to 224 px and embedded with DinoBloom-B
(class token, scaled to unit length). The two probes are multinomial logistic regressions on this embedding
(docs/downstream.md describes how they were trained):
  local        trained on the expert-labelled cells of Cohort A in five slide folds; a slide is scored by the fold
               that did not see it (fold = crc32(slide id) % 5),
  independent  trained on the public bone-marrow single-cell set of Matek et al. (2021), no Cohort A cell involved;
               it has no megakaryocyte class (its logit is fixed at -30).
Tile positions use one pixel size for both axes, the DICOM row spacing (openslide mpp-y), as our Cohort A run did.

Usage: python scripts/check_downstream_tiles.py --cohort data/A --slides /path/to/slides --slide <id> [--n 200]
"""
import argparse
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "atlas"))
from embed_cells import MEAN, STD, dinobloom_b  # noqa: E402
from smearlens import slide as slide_lib  # noqa: E402

TILE_UM, ROOT = 38.64, Path(__file__).resolve().parents[1]


def probe(cls, slide, P, tag):
    f = zlib.crc32(slide.encode()) % 5
    z = ((cls - P[f"{tag}/mu"][f]) / P[f"{tag}/sd"][f]) @ P[f"{tag}/W"][f].T + P[f"{tag}/b"][f]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", default="data/A", type=Path)
    ap.add_argument("--slides", required=True, type=Path)
    ap.add_argument("--slide", required=True)
    ap.add_argument("--probes", default=ROOT / "weights" / "cell_probes.npz", type=Path)
    ap.add_argument("--n", default=200, type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t = pd.read_parquet(a.cohort / "downstream_tiles.parquet")
    t = t[t.slide == a.slide].reset_index(drop=True)
    if t.empty:
        raise SystemExit(f"{a.slide} is not one of the downstream slides")
    t = t.iloc[np.sort(np.random.default_rng(0).choice(len(t), min(a.n, len(t)), replace=False))]
    s = slide_lib.open_slide(str(a.slides / a.slide))
    mpp = float(s.properties["openslide.mpp-y"])
    side = int(round(TILE_UM / mpp))
    crops = []
    for x, y in zip(t.x_um, t.y_um):
        x0, y0 = int(round(x / mpp)) - side // 2, int(round(y / mpp)) - side // 2
        im = np.asarray(s.read_region((x0, y0), 0, (side, side))).astype(np.float32)
        alpha = im[..., 3:4] / 255                      # outside the scanned area is transparent: white
        im = (im[..., :3] * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
        crops.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
    model = dinobloom_b().to(a.device)
    x = torch.from_numpy(((np.stack(crops).astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=a.device.startswith("cuda")):
        cls = np.concatenate([model(x[b:b + 64].to(a.device)).float().cpu().numpy() for b in range(0, len(x), 64)])
    cls /= np.linalg.norm(cls, axis=1, keepdims=True) + 1e-9

    P = np.load(a.probes, allow_pickle=False)
    for tag in ("local", "independent"):
        names = list(P[f"{tag}/names"])
        mine, table = probe(cls, a.slide, P, tag), t[[f"{tag} {n}" for n in names]].to_numpy(float)
        print(f"{tag:12s} max |difference| {np.abs(mine - table).max():.4f}, same top group in "
              f"{(mine.argmax(1) == table.argmax(1)).mean():.1%} of {len(t)} tiles")


if __name__ == "__main__":
    main()
