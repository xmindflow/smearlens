#!/usr/bin/env python
"""Atlas step 1: training tiles from the Cohort A slides and their expert annotations.

For every slide:
  - random tiles over the whole tissue (thin and thick areas, edges, particles), 768 px at 0.23 um/px;
  - every expert rectangle (plus a 24 um margin) at 0.23 um/px, with the consensus cells inside it.
Rectangles larger than 400 um are skipped, as their cells are not boxed exhaustively.

Slides: all slides that are not among the ranking slides of the Cohort A table (training), plus the ranking slides
that have consensus cells (held out for validation). Each slide folder is what `idc download` writes for one
PatientID (image and annotation series, in any sub-folders; see docs/data.md).

Usage: python scripts/atlas/make_tiles.py --slides slides --regions data/A/regions.parquet --out atlas_data/tiles
       [--part 0/4]   (to run four copies in parallel: --part 0/4, 1/4, 2/4, 3/4)
"""
import argparse
import os
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from smearlens.atlas_training import TILE_PX, TILE_UM, idc_series, idc_shapes
from smearlens.slide import open_slide, pixel_size

MARGIN_UM = 24.0
MAX_RECT_UM = 400.0
RANDOM_DRAWS = 150      # tile positions drawn per slide; the first --random-tiles are kept


def read_um(slide, mpp, x0, y0, w_um, h_um):
    """Area with top-left (x0, y0) in full-resolution pixels and size in um, at 0.23 um/px."""
    level = max(i for i, d in enumerate(slide.level_downsamples) if d * mpp <= TILE_UM * 1.01)
    ds = slide.level_downsamples[level]
    w, h = int(round(w_um / (mpp * ds))), int(round(h_um / (mpp * ds)))
    im = np.asarray(slide.read_region((int(x0), int(y0)), level, (w, h)).convert("RGBA")).astype(np.float32)
    alpha = im[..., 3:] / 255
    im = (im[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.resize(im, (int(round(w_um / TILE_UM)), int(round(h_um / TILE_UM))), interpolation=cv2.INTER_AREA)


def jpeg(im):
    return np.frombuffer(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1], np.uint8)


def random_tiles(slide, mpp, slide_id, n):
    """n tiles at random tissue positions (seeded by the slide id); tissue = overview pixels darker than glass."""
    level = slide.level_count - 1
    while level > 0 and slide.level_downsamples[level] * mpp > 8:
        level -= 1
    ds = slide.level_downsamples[level]
    grey = np.asarray(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB")).astype(np.float32)
    grey = grey.mean(2)
    tissue = (grey < np.percentile(grey, 99) - 18) & (grey > 30)
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    side = TILE_PX * TILE_UM / (mpp * ds)
    inner = cv2.erode(tissue.astype(np.uint8), np.ones((max(1, int(side * 0.5)),) * 2, np.uint8)).astype(bool)
    ys, xs = np.nonzero(inner if inner.sum() > 50 else tissue)
    rng = np.random.default_rng(zlib.crc32(slide_id.encode()))
    picks = rng.choice(len(xs), min(RANDOM_DRAWS, len(xs)), replace=False) if len(xs) else []
    tiles, centres = [], []
    half = TILE_PX * TILE_UM / mpp / 2
    for i in picks:
        cx, cy = (xs[i] + rng.random()) * ds, (ys[i] + rng.random()) * ds
        if len(tiles) < n:
            tiles.append(jpeg(read_um(slide, mpp, cx - half, cy - half, TILE_PX * TILE_UM, TILE_PX * TILE_UM)))
            centres.append((cx, cy))
    return tiles, centres


def expert_rectangles(slide, mpp, series):
    """Every expert rectangle with a margin, its position in the tile and the consensus cells inside it."""
    cells = idc_shapes(series, "Consensus")
    tiles, rects, labels, boxes = [], [], [], []
    f = mpp / TILE_UM                                          # full-resolution pixels -> tile pixels
    for _, x0, y0, x1, y1 in idc_shapes(series, "Monolayer"):
        m = MARGIN_UM / mpp
        X0, Y0 = x0 - m, y0 - m
        w_um, h_um = (x1 - x0) * mpp + 2 * MARGIN_UM, (y1 - y0) * mpp + 2 * MARGIN_UM
        if max(w_um, h_um) > MAX_RECT_UM:
            continue
        tiles.append(jpeg(read_um(slide, mpp, X0, Y0, w_um, h_um)))
        rects.append(np.array([(x0 - X0) * f, (y0 - Y0) * f, (x1 - X0) * f, (y1 - Y0) * f], np.float32))
        inside = [c for c in cells if x0 - 5 <= (c[1] + c[3]) / 2 <= x1 + 5 and y0 - 5 <= (c[2] + c[4]) / 2 <= y1 + 5]
        labels.append(np.array([c[0] for c in inside], object))
        boxes.append(np.array([[(c[1] - X0) * f, (c[2] - Y0) * f, (c[3] - X0) * f, (c[4] - Y0) * f] for c in inside],
                              np.float32).reshape(-1, 4))
    return tiles, rects, labels, boxes


def as_object_array(items):
    out = np.empty(len(items), object)
    out[:] = items
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--slides", required=True, help="folder with one sub-folder per slide (PatientID)")
    ap.add_argument("--annotations", help="folder with the annotation series, if not inside the slide folders")
    ap.add_argument("--regions", default="data/A/regions.parquet", help="Cohort A table (defines the ranking slides)")
    ap.add_argument("--out", default="atlas_data/tiles")
    ap.add_argument("--random-tiles", type=int, default=60, help="random tiles per slide (default 60)")
    ap.add_argument("--part", default="0/1", help="i/n: process every n-th slide starting at i")
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ranking = set(pd.read_parquet(a.regions, columns=["slide"]).slide)

    for slide_id in sorted(os.listdir(a.slides))[i::n]:
        target = out / f"{slide_id}.npz"
        if target.exists():
            continue
        series = idc_series(os.path.join(a.slides, slide_id))
        if a.annotations and os.path.isdir(os.path.join(a.annotations, slide_id)):
            series.update({k: v for k, v in idc_series(os.path.join(a.annotations, slide_id)).items() if k != "slide"})
        has_cells = any(d.startswith("Consensus") for d in series)
        if "slide" not in series or (slide_id in ranking and not has_cells):
            continue
        slide = open_slide(max(series["slide"], key=os.path.getsize))
        mpp = pixel_size(slide)[0]
        rand, centres = random_tiles(slide, mpp, slide_id, a.random_tiles)
        rect_tiles, rects, labels, boxes = expert_rectangles(slide, mpp, series)
        np.savez(target, rand=as_object_array(rand), rand_xy=np.array(centres, np.float32).reshape(-1, 2),
                 roi=as_object_array(rect_tiles), roi_rect=np.array(rects, np.float32).reshape(-1, 4),
                 roi_lab=as_object_array(labels), roi_box=as_object_array(boxes), base_mpp=mpp, mpp=TILE_UM)
        print(slide_id, len(rand), "random tiles,", len(rect_tiles), "rectangles,", sum(len(x) for x in labels),
              "cells", flush=True)


if __name__ == "__main__":
    main()
