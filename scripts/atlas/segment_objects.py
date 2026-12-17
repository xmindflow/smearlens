#!/usr/bin/env python
"""Atlas step 2: Cellpose-SAM objects and dense maps of every training tile.

For every object: centre, size, shape, colour, nuclear stain, contact with other objects and sharpness. For every
tile, four dense maps on the 16 px grid (3.68 um): glass share, stained area outside objects (unresolved stain),
object cover and Laplacian focus energy. Nothing is classified here; step 3 learns which objects are nucleated.
Needs Cellpose 4 (Cellpose-SAM): uv pip install -e ".[atlas]".

Usage: python scripts/atlas/segment_objects.py --tiles atlas_data/tiles --out atlas_data/objects [--part 0/2]
Writes <slide>.parquet (objects) and <slide>_maps.npz (dense maps) per slide.
"""
import argparse
import glob
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from smearlens.atlas_training import GRID_PX, TILE_UM, decode

COLUMNS = ["obj", "x", "y", "area_um2", "d_um", "extent", "r", "g", "b", "n_p50", "n_p90", "nf05", "nf10", "nf15",
           "touch", "sharp", "gmin", "dark_frac", "g_p10", "g_sd"]


def nuclear_stain(rgb):
    """Green absorption minus the mean of red and blue absorption (high in nuclei)."""
    od = -np.log((rgb.astype(np.float32) + 1) / 256)
    return od[..., 1] - 0.5 * (od[..., 0] + od[..., 2])


def object_table(rgb, labels):
    from skimage.filters import threshold_otsu
    stain = nuclear_stain(rgb)
    grey = rgb.mean(2).astype(np.float32)
    sharp = np.abs(cv2.Laplacian(cv2.GaussianBlur(grey, (3, 3), 0), cv2.CV_32F))
    ids = np.arange(1, labels.max() + 1)
    if not len(ids):
        return pd.DataFrame(columns=COLUMNS)
    slices = ndi.find_objects(labels)
    hi = ndi.grey_dilation(labels, size=3)
    lo = ndi.grey_erosion(np.where(labels == 0, 2 ** 30, labels), size=3)
    contact = (labels > 0) & ((hi > labels) | (lo < labels))          # pixel next to a different object
    inside = grey[labels > 0]
    dark_level = threshold_otsu(inside[::7]) if inside.size > 100 else 0   # nuclei: darkest stained pixels of the tile
    rows = []
    for i, s in zip(ids, slices):
        if s is None:
            continue
        m = labels[s] == i
        area = m.sum()
        if area < 20:
            continue
        border = m & ~ndi.binary_erosion(m)
        st, g = stain[s][m], grey[s][m]
        h, w = m.shape
        cy, cx = ndi.center_of_mass(m)
        rows.append((i, cx + s[1].start, cy + s[0].start, area * TILE_UM ** 2, 2 * np.sqrt(area / np.pi) * TILE_UM,
                     area / (h * w), *rgb[s][m].mean(0), np.percentile(st, 50), np.percentile(st, 90),
                     (st > 0.05).mean(), (st > 0.10).mean(), (st > 0.15).mean(),
                     contact[s][border].mean() if border.any() else 0, sharp[s][m].mean(), g.min(),
                     (g < dark_level).mean(), np.percentile(g, 10), g.std()))
    return pd.DataFrame(rows, columns=COLUMNS)


def dense_maps(rgb, labels, glass_level):
    grey = rgb.mean(2)
    h, w = grey.shape[0] // GRID_PX, grey.shape[1] // GRID_PX

    def pool(x):
        return x[:h * GRID_PX, :w * GRID_PX].reshape(h, GRID_PX, w, GRID_PX).mean((1, 3))
    glass = (grey > glass_level) & (nuclear_stain(rgb) < 0.03)
    unresolved = ~glass & (labels == 0)
    focus = cv2.Laplacian(cv2.GaussianBlur(grey.astype(np.float32), (3, 3), 0), cv2.CV_32F) ** 2
    return np.stack([pool(glass.astype(np.float32)), pool(unresolved.astype(np.float32)),
                     pool((labels > 0).astype(np.float32)), pool(focus)]).astype(np.float16)


def main():
    import torch
    from cellpose import models
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="atlas_data/tiles")
    ap.add_argument("--out", default="atlas_data/objects")
    ap.add_argument("--random-tiles", type=int, default=60, help="random tiles per slide to segment (default 60)")
    ap.add_argument("--part", default="0/1", help="i/n: process every n-th slide starting at i")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    os.makedirs(a.out, exist_ok=True)
    model = models.CellposeModel(gpu=a.device.startswith("cuda"), device=torch.device(a.device))
    t0 = time.time()
    for f in sorted(glob.glob(os.path.join(a.tiles, "*.npz")))[i::n]:
        slide_id = Path(f).stem
        target = os.path.join(a.out, f"{slide_id}.parquet")
        if os.path.exists(target):
            continue
        t = np.load(f, allow_pickle=True)
        items = ([("rand", j, b) for j, b in enumerate(t["rand"][:a.random_tiles])]
                 + [("roi", j, b) for j, b in enumerate(t["roi"])])
        images = [decode(b).copy() for _, _, b in items]
        if not images:
            continue
        glass_level = np.percentile(np.concatenate([im.mean(2).ravel()[::97] for im in images]), 97) - 12
        objects, maps = [], {}
        for b in range(0, len(images), 8):
            masks = model.eval(images[b:b + 8], flow_threshold=.4, cellprob_threshold=0., batch_size=32)[0]
            for (kind, j, _), im, lab in zip(items[b:b + 8], images[b:b + 8], masks):
                lab = lab.astype(np.int32)
                o = object_table(im, lab)
                if len(o):
                    objects.append(o.assign(kind=kind, tile=j))
                maps[f"{kind}{j}"] = dense_maps(im, lab, glass_level)
        pd.concat(objects).to_parquet(target)
        np.savez_compressed(os.path.join(a.out, f"{slide_id}_maps.npz"), glass_level=glass_level, **maps)
        print(slide_id, len(images), "tiles,", sum(len(o) for o in objects), "objects,", f"{time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
