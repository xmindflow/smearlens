#!/usr/bin/env python
"""Atlas step 4: DinoBloom-B embeddings of expert cells and of nucleated objects.

Embeds (a) every consensus cell in the expert rectangles and (b) every object with p_nuc > 0.3 in every tile, with
the same crop: a 38 um square around the centre, resized to 224 px. Step 5 fits the cell-state and lineage heads on
(a) of the training slides and applies them to (b).

DinoBloom-B (Koch et al., MICCAI 2024) is downloaded from its authors' Zenodo record on first use.

Usage: python scripts/atlas/embed_cells.py --tiles atlas_data/tiles --objects atlas_data/objects_classified
       --out atlas_data/cell_embeddings [--part 0/2]
"""
import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from smearlens.atlas_training import TILE_UM, decode

DINOBLOOM_B = "https://zenodo.org/records/10908163/files/DinoBloom-B.pth"
HALF = int(round(38 / TILE_UM / 2))                             # half crop side in tile pixels
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def dinobloom_b(weights=None):
    """DinoBloom-B: a DINOv2 ViT-B/14 at 224 px; returns the class token."""
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=False, verbose=False)
    if weights:
        raw = torch.load(weights, map_location="cpu", weights_only=True)
    else:
        raw = torch.hub.load_state_dict_from_url(DINOBLOOM_B, map_location="cpu", weights_only=True)
    raw = raw.get("teacher", raw)
    state = {k.replace("backbone.", ""): v for k, v in raw.items() if "dino_head" not in k and "ibot_head" not in k}
    model.pos_embed = torch.nn.Parameter(torch.zeros(1, 1 + (224 // 14) ** 2, 768))   # 224 px instead of 518 px
    model.load_state_dict(state, strict=True)
    return model.eval()


def crop(padded, x, y):
    x, y = int(round(x)) + HALF, int(round(y)) + HALF
    return cv2.resize(padded[y - HALF:y + HALF, x - HALF:x + HALF], (224, 224), interpolation=cv2.INTER_LINEAR)


def pad(im):
    return np.pad(im, ((HALF, HALF), (HALF, HALF), (0, 0)), constant_values=255)


@torch.no_grad()
def embed(model, crops, device):
    out = []
    for b in range(0, len(crops), 256):
        x = (np.stack(crops[b:b + 256]).astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device).half()
        out.append(model(x).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, 768), np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="atlas_data/tiles")
    ap.add_argument("--objects", default="atlas_data/objects_classified")
    ap.add_argument("--out", default="atlas_data/cell_embeddings")
    ap.add_argument("--weights", help="local DinoBloom-B.pth (otherwise downloaded)")
    ap.add_argument("--part", default="0/1", help="i/n: process every n-th slide starting at i")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    i, n = map(int, a.part.split("/"))
    os.makedirs(a.out, exist_ok=True)
    model = dinobloom_b(a.weights).to(a.device).half()
    for f in sorted(glob.glob(os.path.join(a.objects, "*.parquet")))[i::n]:
        s = Path(f).stem
        target = os.path.join(a.out, f"{s}.npz")
        if os.path.exists(target):
            continue
        t = np.load(os.path.join(a.tiles, f"{s}.npz"), allow_pickle=True)
        o = pd.read_parquet(f)
        o = o[o.p_nuc > 0.3]
        expert_crops, expert_labels, expert_tiles = [], [], []
        for j in range(len(t["roi"])):
            labels, boxes = t["roi_lab"][j], t["roi_box"][j]
            if labels is None or not len(labels):
                continue
            im = pad(decode(t["roi"][j]))
            for label, b in zip(labels, boxes):
                expert_crops.append(crop(im, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
                expert_labels.append(label)
                expert_tiles.append(j)
        object_crops, object_rows = [], []
        for (kind, j), q in o.groupby(["kind", "tile"]):
            im = pad(decode(t[kind][j]))
            for r in q.itertuples():
                object_crops.append(crop(im, r.x, r.y))
                object_rows.append(r.Index)
        np.savez(target, exp_emb=embed(model, expert_crops, a.device), exp_lab=np.array(expert_labels, object),
                 exp_tile=np.array(expert_tiles), obj_emb=embed(model, object_crops, a.device),
                 obj_idx=np.array(object_rows))
        print(s, len(expert_crops), "expert cells,", len(object_crops), "objects", flush=True)


if __name__ == "__main__":
    main()
