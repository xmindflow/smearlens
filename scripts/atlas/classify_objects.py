#!/usr/bin/env python
"""Atlas step 3: which Cellpose objects are nucleated cells?

Learned from the experts: inside an expert rectangle every nucleated cell is boxed. The object nearest the centre of
a box of a nucleated class is a positive; an object inside the rectangle but in no box is a negative (red cell,
platelet, debris). A gradient-boosted classifier on colour, darkness, size and shape features (colour and darkness
also relative to the slide median) is trained on the training slides and checked on the held-out slides.

Usage: python scripts/atlas/classify_objects.py --tiles atlas_data/tiles --objects atlas_data/objects
       --regions data/A/regions.parquet --out atlas_data/objects_classified
Writes <slide>.parquet (objects with p_nuc) and object_classifier.joblib.
"""
import argparse
import glob
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

NOT_NUCLEATED = {"thrombocyte", "giant_platelet", "thrombocyte_aggregate", "spicule", "artifact", "erythrocyte",
                 "no_consensus_found", "neutrophil_extracellular_trap"}
FEATURES = ["area_um2", "d_um", "extent", "r", "g", "b", "n_p50", "n_p90", "touch", "sharp", "gmin", "dark_frac",
            "g_p10", "g_sd"]
RELATIVE = ["r", "g", "b", "n_p50", "n_p90", "gmin", "g_p10", "g_sd", "sharp"]


def features(o):
    X = o[FEATURES].copy()
    for c in RELATIVE:
        X[c + "_s"] = o[c] - o[c].median()                       # relative to the slide: stain differences
    X["rb"] = o.r - o.b
    X["gb"] = o.g - o.b
    return X


def expert_labels(o, t):
    """1 = nucleated, 0 = other object, -1 = unknown (outside the expert rectangles)."""
    y = np.full(len(o), -1)
    for i in range(len(t["roi"])):
        labels, boxes, rect = t["roi_lab"][i], t["roi_box"][i], t["roi_rect"][i]
        if labels is None or not len(labels):
            continue
        q = o[(o.kind == "roi") & (o.tile == i)]
        in_rect = ((q.x >= rect[0]) & (q.x <= rect[2]) & (q.y >= rect[1]) & (q.y <= rect[3])).to_numpy()
        xs, ys = q.x.to_numpy(), q.y.to_numpy()
        in_box = np.zeros(len(q), bool)
        positives = []
        for label, b in zip(labels, boxes):
            m = (xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])
            in_box |= m
            if label in NOT_NUCLEATED or not m.any():
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            positives.append(np.where(m)[0][np.argmin((xs[m] - cx) ** 2 + (ys[m] - cy) ** 2)])
        idx = q.index.to_numpy()
        y[idx[in_rect & ~in_box]] = 0
        y[idx[positives]] = 1
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="atlas_data/tiles")
    ap.add_argument("--objects", default="atlas_data/objects")
    ap.add_argument("--regions", default="data/A/regions.parquet", help="Cohort A table (held-out = ranking slides)")
    ap.add_argument("--out", default="atlas_data/objects_classified")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    held_out = set(pd.read_parquet(a.regions, columns=["slide"]).slide)

    tables, X, y, test = {}, [], [], []
    for f in sorted(glob.glob(os.path.join(a.objects, "*.parquet"))):
        s = Path(f).stem
        o = pd.read_parquet(f).reset_index(drop=True)
        tables[s] = o
        labels = expert_labels(o, np.load(os.path.join(a.tiles, f"{s}.npz"), allow_pickle=True))
        known = labels >= 0
        X.append(features(o)[known])
        y.append(labels[known])
        test += [s in held_out] * int(known.sum())
    X, y, test = pd.concat(X), np.concatenate(y), np.array(test)
    print(f"{len(y)} labelled objects ({int(y.sum())} nucleated)")

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(X[~test], y[~test])
    p = clf.predict_proba(X[test])[:, 1]
    hit = (p > 0.5) & (y[test] == 1)
    print(f"held-out slides: AUC {roc_auc_score(y[test], p):.3f}, recall {hit.sum() / (y[test] == 1).sum():.3f}, "
          f"precision {hit.sum() / max(1, (p > 0.5).sum()):.3f}")
    joblib.dump(clf, os.path.join(a.out, "object_classifier.joblib"))
    for s, o in tables.items():
        o.assign(p_nuc=clf.predict_proba(features(o))[:, 1].astype(np.float32)).to_parquet(
            os.path.join(a.out, f"{s}.parquet"))


if __name__ == "__main__":
    main()
