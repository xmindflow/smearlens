#!/usr/bin/env python
"""Embed the candidate regions of a cohort table with both encoders (UNI and DINOv3).

Writes uni.npy and dinov3_l.npy next to the table, row-aligned with it. With --atlas, it also adds the atlas region
measurements (columns 'n ...', 'd ...') and the pseudo-labels to the table, as needed for a new training cohort.
The Cohort A table of the paper already contains them.

Each slide is saved to <cohort>/parts/<slide>.npz as soon as it is done; a run that stops can be started again with the
same command and continues with the slides that are missing. A saved slide is reused only if its regions (centres,
row order, size), the encoders and the atlas weights are unchanged; otherwise it is computed again. The parts can be
deleted once the .npy files exist.

Usage: python scripts/extract_features.py --cohort data/A --slides /path/to/slides [--atlas weights/smearlens_atlas.pt]
The slide of a row is found as SLIDES/<slide> (file or DICOM series folder) or SLIDES/<slide>.* .
"""
import argparse
import glob
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from smearlens import atlas as atlas_lib
from smearlens import slide as slide_lib
from smearlens.encoders import Encoders
from smearlens.heads import pseudo_labels_all
from smearlens.pipeline import SlideReader


ENCODER_IDS = "MahmoodLab/uni|facebook/dinov3-vitl16-pretrain-lvd1689m"


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(name, xy, region_um, atlas_hash):
    """Identifies what a saved slide was computed from: slide, region centres in row order, region size, encoders and
    atlas weights. A saved slide whose fingerprint differs is computed again."""
    h = hashlib.sha256(f"{name}|{region_um:.4f}|{ENCODER_IDS}|{atlas_hash}|".encode())
    h.update(np.ascontiguousarray(np.round(xy, 3), np.float64).tobytes())
    return h.hexdigest()


def find_slide(root, name):
    hits = [p for p in [root / name] if p.exists()] + sorted(glob.glob(str(root / f"{name}.*")))
    if not hits:
        raise FileNotFoundError(f"slide {name} not found under {root}")
    return str(hits[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", type=Path, required=True, help="folder with regions.parquet")
    ap.add_argument("--slides", type=Path, required=True)
    ap.add_argument("--atlas", default=None, help="also measure every region with the atlas")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    table = pd.read_parquet(a.cohort / "regions.parquet")
    encoders = Encoders(a.device)
    net = atlas_lib.load(a.atlas, a.device) if a.atlas else None
    atlas_hash = file_hash(a.atlas) if a.atlas else "none"
    feats = {"uni": np.zeros((len(table), 1024), np.float16), "dinov3_l": np.zeros((len(table), 2048), np.float16)}
    measured = []
    parts = a.cohort / "parts"
    parts.mkdir(exist_ok=True)
    for i, (name, rows) in enumerate(table.groupby("slide").indices.items()):
        part = parts / f"{name}.npz"
        xy = table[["x_um", "y_um"]].to_numpy(float)[rows]
        region_um = float(table.region_um.iloc[rows[0]])
        key = fingerprint(name, xy, region_um, atlas_hash)
        if part.exists():
            z = np.load(part)
            if "fingerprint" in z.files and str(z["fingerprint"]) == key:
                for v in feats:
                    feats[v][rows] = z[v]
                if net is not None:
                    measured.append(pd.DataFrame(z["measured"], index=table.index[rows], columns=list(z["columns"])))
                print(f"{i + 1}/{table.slide.nunique()} {name}: already done", flush=True)
                continue
        path = find_slide(a.slides, name)
        mpp = slide_lib.pixel_size(slide_lib.open_slide(path))
        reader = SlideReader(path, mpp)
        for b in range(0, len(rows), a.batch):
            f = encoders(reader.read(xy[b:b + a.batch], slide_lib.ENCODER_UM, 224))
            for v in feats:
                feats[v][rows[b:b + a.batch]] = f[v]
            if net is not None:
                p = atlas_lib.crop_px(region_um)
                crops = reader.read(xy[b:b + a.batch], p * atlas_lib.ATLAS_UM, p)
                measured.append(pd.DataFrame(atlas_lib.measure_regions(net, crops, region_um, a.device),
                                             index=table.index[rows[b:b + a.batch]]))
        reader.close()
        done = {v: feats[v][rows] for v in feats} | {"fingerprint": np.array(key)}
        if net is not None:
            m = pd.concat(measured[-((len(rows) + a.batch - 1) // a.batch):])
            done |= {"measured": m.to_numpy(np.float32), "columns": np.array(m.columns, dtype=str)}
        np.savez(part.with_suffix(".tmp.npz"), **done)
        part.with_suffix(".tmp.npz").replace(part)
        print(f"{i + 1}/{table.slide.nunique()} {name}: {len(rows)} regions", flush=True)
    for v, x in feats.items():
        np.save(a.cohort / f"{v}.npy", x)
    if net is not None:
        m = pd.concat(measured)
        table = table.drop(columns=[c for c in m.columns if c in table.columns]).join(m)
        table["pseudo"] = pseudo_labels_all(table)
        table.to_parquet(a.cohort / "regions.parquet", index=False)


if __name__ == "__main__":
    main()
