#!/usr/bin/env python
"""Train the two cell-type probes of the downstream evaluation and build the expert myelograms, from public data.

Three steps:

  cells        every consensus cell of the Cohort A slides (IDC annotation series "Consensus", at least two experts
               per cell): label, box and the DinoBloom-B class token of the 38.64 µm tile centred on the cell (GPU).
  local        the local probe: multinomial logistic regression on these embeddings in five slide folds
               (crc32 of the slide id modulo 5), and the expert myelogram of every slide (expert_myelogram.csv).
  independent  the independent probe, trained on the bone-marrow cell images of Matek et al. (2021), which contain no
               Cohort A cell. Download: https://doi.org/10.7937/TCIA.AXH3-T579 (TCIA, CC BY 4.0); --matek is the
               folder with one sub-folder per class abbreviation (BLA, EBO, ...).

Both probes predict 12 groups (GROUPS below) from the unit-length class token, standardised with the training mean and
SD (C = 0.5, balanced class weights). They are written into one file in the layout of weights/cell_probes.npz
(local/... and independent/...: W, b, mu, sd, names, acc); a step updates only its own part.

Usage:
  python scripts/train_cell_probes.py cells --slides slides [--annotations annotations] --out probe_data
  python scripts/train_cell_probes.py local --cells probe_data --out weights/my_cell_probes.npz
  python scripts/train_cell_probes.py independent --cells probe_data --matek /path/to/matek --out weights/my_cell_probes.npz
"""
import argparse
import glob
import os
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "atlas"))
from embed_cells import MEAN, STD, dinobloom_b  # noqa: E402

TILE_UM = 38.64
GROUPS = {
    "blast": ["lymphocytic_blast", "myelocytic_blast", "monocytic_blast", "unknown_blast", "myeloid_precursor_cell",
              "lymphoid_precursor_cell"],
    "promyelocyte": ["promyelocyte"],
    "myelocyte/metamyelocyte": ["neutrophilic_myelocyte", "neutrophilic_metamyelocyte",
                                "degranulated_neutrophilic_myelocyte", "degranulated_neutrophilic_metamyelocyte"],
    "neutrophil band/segmented": ["neutrophilic_band", "segmented_neutrophil"],
    "eosinophil lineage": ["segmented_eosinophil", "eosinophilic_myelocyte", "eosinophilic_metamyelocyte",
                           "eosinophilic_band"],
    "basophil lineage": ["segmented_basophil", "basophilic_myelocyte", "basophilic_metamyelocyte", "basophilic_band"],
    "monocyte": ["monocyte", "promonocyte"],
    "lymphocyte/plasma": ["lymphocyte", "lymphoidocyte", "prolymphocyte", "plasma_cell"],
    "erythroid": ["proerythroblast", "basophilic_erythroblast", "polychromatic_erythroblast",
                  "orthochromatic_erythroblast"],
    "megakaryocyte": ["megakaryocyte", "micromegakaryocyte", "promegakaryocyte"],
    "_damaged": ["damaged_cell", "smudge_cell"],
    "_non-nucleated/other": ["thrombocyte", "erythrocyte", "artifact", "spicule", "technically_unfit",
                             "giant_platelet", "thrombocyte_aggregate"],
}
NAMES = list(GROUPS)
MYELO = [g for g in NAMES if not g.startswith("_")]
GROUP_OF = {label: i for i, labels in enumerate(GROUPS.values()) for label in labels}
# Matek et al. (2021) class abbreviations -> groups; the set has no megakaryocytes.
MATEK = {"BLA": "blast", "LYI": "blast", "PMO": "promyelocyte", "FGC": "promyelocyte",
         "MYB": "myelocyte/metamyelocyte", "MMZ": "myelocyte/metamyelocyte", "NGB": "neutrophil band/segmented",
         "NGS": "neutrophil band/segmented", "EOS": "eosinophil lineage", "ABE": "eosinophil lineage",
         "BAS": "basophil lineage", "MON": "monocyte", "LYT": "lymphocyte/plasma", "PLM": "lymphocyte/plasma",
         "HAC": "lymphocyte/plasma", "EBO": "erythroid", "PEB": "erythroid", "KSC": "_damaged",
         "ART": "_non-nucleated/other", "NIF": "_non-nucleated/other", "OTH": "_non-nucleated/other"}
MATEK_CAP, MATEK_SIZES = 4000, (224, 176, 144)


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def embed(model, images, device):
    """DinoBloom-B class tokens of 224 px RGB images (fp16 autocast on a GPU)."""
    import torch
    out = []
    for b in range(0, len(images), 256):
        x = torch.from_numpy(((np.stack(images[b:b + 256]).astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def save_probe(path, tag, W, b, mu, sd, acc):
    old = dict(np.load(path, allow_pickle=False)) if Path(path).exists() else {}
    old = {k: v for k, v in old.items() if not k.startswith(tag + "/")}
    new = {f"{tag}/W": np.asarray(W, np.float32), f"{tag}/b": np.asarray(b, np.float32),
           f"{tag}/mu": np.asarray(mu, np.float32), f"{tag}/sd": np.asarray(sd, np.float32),
           f"{tag}/names": np.array(NAMES), f"{tag}/acc": np.asarray(acc, float)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **old, **new)
    print(f"{tag} probe -> {path}")


def step_cells(a):
    from smearlens.atlas_training import idc_series, idc_shapes
    from smearlens.slide import open_slide
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = dinobloom_b(a.dinobloom).to(a.device)
    for sid in sorted(os.listdir(a.slides)):
        target = out / f"{sid}.npz"
        if target.exists():
            continue
        series = idc_series(os.path.join(a.slides, sid))
        if a.annotations and os.path.isdir(os.path.join(a.annotations, sid)):
            series.update({k: v for k, v in idc_series(os.path.join(a.annotations, sid)).items() if k != "slide"})
        cells = [c for c in idc_shapes(series, "Consensus") if c[0] in GROUP_OF] if "slide" in series else []
        if not cells:
            continue
        slide = open_slide(max(series["slide"], key=os.path.getsize))
        mpp = float(slide.properties["openslide.mpp-y"])        # one pixel size for both axes, as in our run
        side = int(round(TILE_UM / mpp))
        tiles = []
        for _, x0, y0, x1, y1 in cells:
            px, py = int(round((x0 + x1) / 2)) - side // 2, int(round((y0 + y1) / 2)) - side // 2
            im = np.asarray(slide.read_region((px, py), 0, (side, side))).astype(np.float32)
            alpha = im[..., 3:4] / 255
            im = (im[..., :3] * alpha + 255 * (1 - alpha)).round().astype(np.uint8)
            tiles.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
        np.savez(target, label=np.array([c[0] for c in cells]), box=np.array([c[1:] for c in cells], np.float32),
                 cls=embed(model, tiles, a.device).astype(np.float32))
        print(sid, len(cells), "cells", flush=True)


def load_cells(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    z = [np.load(f, allow_pickle=False) for f in files]
    slides = np.concatenate([[Path(f).stem] * len(d["label"]) for f, d in zip(files, z)])
    labels = np.concatenate([d["label"] for d in z])
    return slides, np.array([GROUP_OF[x] for x in labels]), unit(np.concatenate([d["cls"] for d in z]))


def step_local(a):
    from sklearn.linear_model import LogisticRegression
    slides, y, X = load_cells(a.cells)
    fold = np.array([zlib.crc32(s.encode()) % 5 for s in slides])
    W, B, MU, SD, acc = [], [], [], [], []
    for f in range(5):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        lr = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
        p = lr.predict((X[te] - mu) / sd)
        acc.append(((p == y[te]).mean(), np.mean([np.mean(p[y[te] == c] == c) for c in np.unique(y[te])])))
        W.append(lr.coef_), B.append(lr.intercept_), MU.append(mu), SD.append(sd)
    print(f"local probe: {len(y)} cells on {len(set(slides))} slides, held-out accuracy / balanced accuracy "
          f"{np.mean(acc, 0).round(3)}")
    save_probe(a.out, "local", W, B, MU, SD, acc)
    rows = []
    for s in sorted(set(slides)):
        n = np.bincount(y[slides == s], minlength=len(NAMES))[:len(MYELO)]
        rows.append({"slide": s, "n_myelo": int(n.sum()), **{g: c / max(n.sum(), 1) for g, c in zip(MYELO, n)}})
    pd.DataFrame(rows).to_csv(a.myelogram, index=False)
    print(f"expert myelogram of {len(rows)} slides -> {a.myelogram}")


def step_independent(a):
    from sklearn.linear_model import LogisticRegression
    model = dinobloom_b(a.dinobloom).to(a.device)
    rng, files, y = np.random.default_rng(0), [], []
    for abbr, group in MATEK.items():
        fs = sorted(glob.glob(os.path.join(a.matek, abbr, "**", "*.jpg"), recursive=True))
        fs = list(rng.permutation(fs)[:MATEK_CAP]) if len(fs) > MATEK_CAP else fs
        files += fs
        y += [NAMES.index(group)] * len(fs)
    if not files:
        raise SystemExit(f"no Matek images found under {a.matek}/<class>/")
    y = np.array(y)
    print(len(files), "Matek cells", flush=True)
    emb = {s: [] for s in MATEK_SIZES}
    for b in range(0, len(files), 256):
        ims = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files[b:b + 256]]
        for s in MATEK_SIZES:                 # resize the 250 px crop to s px, reflect-pad to 224 px
            p = (224 - s) // 2
            emb[s].append(embed(model, [cv2.copyMakeBorder(cv2.resize(i, (s, s), interpolation=cv2.INTER_AREA),
                                                           p, 224 - s - p, p, 224 - s - p, cv2.BORDER_REFLECT)
                                        for i in ims], a.device))
    _, ye, E = load_cells(a.cells)
    me = E.mean(0)
    dist = {}
    for s in MATEK_SIZES:
        emb[s] = unit(np.concatenate(emb[s]))
        m = emb[s].mean(0)
        dist[s] = 1 - m @ me / np.linalg.norm(m) / np.linalg.norm(me)
    size = min(dist, key=dist.get)          # chosen without labels: closest mean embedding to the Cohort A cells
    X = emb[size]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced").fit((X - mu) / sd, y)
    W = np.zeros((len(NAMES), X.shape[1]), np.float32)
    b = np.full(len(NAMES), -30.0, np.float32)            # groups absent from the set (megakaryocytes)
    W[lr.classes_], b[lr.classes_] = lr.coef_, lr.intercept_
    k = np.isin(ye, lr.classes_)
    p = lr.predict((E[k] - mu) / sd)
    acc = ((p == ye[k]).mean(), np.mean([np.mean(p[ye[k] == c] == c) for c in np.unique(ye[k])]))
    print(f"independent probe: input size {size} px (cosine distances {dist}); on the Cohort A cells accuracy / "
          f"balanced accuracy {np.round(acc, 3)}")
    save_probe(a.out, "independent", np.repeat(W[None], 5, 0), np.repeat(b[None], 5, 0), np.repeat(mu[None], 5, 0),
               np.repeat(sd[None], 5, 0), [acc] * 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("cells")
    c.add_argument("--slides", required=True)
    c.add_argument("--annotations")
    c.add_argument("--out", default="probe_data")
    c.add_argument("--device", default="cuda")
    c.add_argument("--dinobloom", help="local DinoBloom-B weights (default: downloaded from Zenodo)")
    loc = sub.add_parser("local")
    loc.add_argument("--cells", default="probe_data")
    loc.add_argument("--out", default="weights/my_cell_probes.npz")
    loc.add_argument("--myelogram", default="probe_data/expert_myelogram.csv")
    ind = sub.add_parser("independent")
    ind.add_argument("--cells", default="probe_data")
    ind.add_argument("--matek", required=True)
    ind.add_argument("--out", default="weights/my_cell_probes.npz")
    ind.add_argument("--device", default="cuda")
    ind.add_argument("--dinobloom", help="local DinoBloom-B weights (default: downloaded from Zenodo)")
    a = ap.parse_args()
    {"cells": step_cells, "local": step_local, "independent": step_independent}[a.step](a)


if __name__ == "__main__":
    main()
