#!/usr/bin/env python
"""Build downstream_tiles.parquet for a cohort from its slides, the input of scripts/evaluate_downstream.py.

A simple version of the table released for Cohort A, for your own slides or to rebuild Cohort A:
  - tiles: 5 x 5 tiles of 38.64 µm in every candidate region of regions.parquet;
  - tissue: glass share below .9 (pixels of the tile with all channels above .86 count as glass);
  - expert regions and counting fields: the expert rectangles of the IDC annotation series ("Monolayer"); counting
    fields are those smaller than 0.1 mm² (without annotations, both columns are false);
  - region_row: the candidate region with the nearest centre (candidate regions can overlap);
  - atlas_damaged_share: smudged and damaged over intact, smudged and damaged cells of that region (the 'n ...'
    columns of regions.parquet, written by scripts/extract_features.py --atlas);
  - the 12 group probabilities of both probes (weights/cell_probes.npz) from DinoBloom-B (GPU).
The Cohort A table that we release used the sampling positions before they were mapped to the region lattice, and a
damaged share per tile from whole-slide atlas maps, so a table built with this script is close to the
released one, not identical. Coordinates follow regions.parquet (x pixel size for x); the released Cohort A table uses the y
pixel size for both axes (docs/technical_notes.md).

Usage: python scripts/make_downstream_tiles.py --cohort data/X --slides slides [--annotations annotations]
       [--slide-ids id1 id2 ...]
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "atlas"))
from embed_cells import dinobloom_b  # noqa: E402
from train_cell_probes import embed, unit  # noqa: E402
from smearlens import slide as slide_lib  # noqa: E402
from smearlens.atlas_training import idc_series, idc_shapes  # noqa: E402

TILE_UM, ROOT = 38.64, Path(__file__).resolve().parents[1]


def probe(cls, sid, P, tag):
    f = zlib.crc32(sid.encode()) % 5
    z = ((cls - P[f"{tag}/mu"][f]) / P[f"{tag}/sd"][f]) @ P[f"{tag}/W"][f].T + P[f"{tag}/b"][f]
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def inside(xy, rects):
    if len(rects) == 0:
        return np.zeros(len(xy), bool)
    x, y = xy[:, :1], xy[:, 1:]
    return ((x >= rects[:, 0]) & (x <= rects[:, 2]) & (y >= rects[:, 1]) & (y <= rects[:, 3])).any(1)


def expert_rectangles(folders, mpp):
    series = {}
    for f in folders:
        if f.is_dir():
            series.update({k: v for k, v in idc_series(str(f)).items() if k != "slide"})
    r = [(x0 * mpp[0], y0 * mpp[1], x1 * mpp[0], y1 * mpp[1]) for _, x0, y0, x1, y1 in idc_shapes(series, "Monolayer")]
    return np.array(r).reshape(-1, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True, type=Path)
    ap.add_argument("--slides", required=True, type=Path)
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--slide-ids", nargs="*", help="default: every slide of regions.parquet")
    ap.add_argument("--probes", default=ROOT / "weights" / "cell_probes.npz", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    R = pd.read_parquet(a.cohort / "regions.parquet")
    P = np.load(a.probes, allow_pickle=False)
    names = list(P["local/names"])
    model = dinobloom_b().to(a.device)
    parts = a.cohort / "downstream_parts"
    parts.mkdir(exist_ok=True)

    for sid in a.slide_ids or sorted(R.slide.unique()):
        target = parts / f"{sid}.parquet"
        if target.exists():
            continue
        s = slide_lib.open_slide(str(a.slides / sid))
        mpp = slide_lib.pixel_size(s)
        r = R[R.slide == sid]
        o = (np.arange(5) - 2) * TILE_UM
        off = np.stack(np.meshgrid(o, o), -1).reshape(-1, 2)
        xy = (r[["x_um", "y_um"]].to_numpy(float)[:, None] + off).reshape(-1, 2)
        rects = expert_rectangles([a.slides / sid] + ([a.annotations / sid] if a.annotations else []), mpp)
        fields = rects[(rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1]) < 1e5] if len(rects) else rects

        _, j = cKDTree(r[["x_um", "y_um"]].to_numpy(float)).query(xy, p=np.inf)
        row = r.index.to_numpy()[j]
        dmg = np.full(len(xy), np.nan)
        if {"n intact", "n smudge", "n damaged"} <= set(R.columns):
            bad = R["n smudge"] + R["n damaged"]
            share = (bad / (bad + R["n intact"])).to_numpy(float)
            dmg = share[row]

        cls, glass = [], []
        for b in range(0, len(xy), 1024):
            crops = [slide_lib.read_square(s, x, y, TILE_UM, 224, mpp) for x, y in xy[b:b + 1024]]
            glass += [(c.min(2) > 0.86 * 255).mean() for c in crops]
            cls.append(embed(model, crops, a.device))
        cls = unit(np.concatenate(cls))
        T = pd.DataFrame({"slide": sid, "x_um": xy[:, 0], "y_um": xy[:, 1], "tissue": np.array(glass) < 0.9,
                          "in_expert_region": inside(xy, rects), "in_counting_field": inside(xy, fields),
                          "region_row": row, "atlas_damaged_share": dmg})
        for tag in ("local", "independent"):
            p = probe(cls, sid, P, tag)
            for i, n in enumerate(names):
                T[f"{tag} {n}"] = p[:, i].astype(np.float32)
        T.to_parquet(target, index=False)
        print(sid, len(T), "tiles", flush=True)

    done = sorted(parts.glob("*.parquet"))
    pd.concat([pd.read_parquet(f) for f in done], ignore_index=True).to_parquet(
        a.cohort / "downstream_tiles.parquet", index=False)
    print(f"{len(done)} slides -> {a.cohort / 'downstream_tiles.parquet'}")


if __name__ == "__main__":
    main()
