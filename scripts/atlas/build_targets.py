#!/usr/bin/env python
"""Atlas step 5: DinoBloom-B cell heads and the training targets of every tile.

(1) Two logistic regressions on the DinoBloom-B embeddings of the consensus cells of the training slides: cell state
    (intact / smudge / damaged / unfit) and lineage (7 groups). Their AUC on the held-out slides is printed.
(2) For every tile, every object becomes a teacher point: centre, p_nuc, area, contact, dark share and the state and
    lineage probabilities of the heads (zero for objects that were not embedded). Expert rectangles also keep the
    rectangle and the expert cells. Dense maps come from step 2.

Usage: python scripts/atlas/build_targets.py --tiles atlas_data/tiles --objects atlas_data/objects_classified
       --maps atlas_data/objects --embeddings atlas_data/cell_embeddings --regions data/A/regions.parquet
       --out atlas_data/targets
"""
import argparse
import glob
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from smearlens.atlas_training import LINEAGE, LINEAGE_OF, STATE

STATES = ["intact", "smudge", "damaged", "unfit"]
LINEAGES = list(LINEAGE)
COLUMNS = ["p_nuc", "area_um2", "touch", "dark_frac"] + [f"s_{c}" for c in STATES] + [f"l_{c}" for c in LINEAGES]


def fit_cell_heads(embedding_dir, held_out):
    E, labels, test = [], [], []
    for f in sorted(glob.glob(os.path.join(embedding_dir, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if len(z["exp_lab"]):
            E.append(z["exp_emb"].astype(np.float32))
            labels += list(z["exp_lab"])
            test += [Path(f).stem in held_out] * len(z["exp_lab"])
    E, labels, test = np.concatenate(E), np.array(labels), np.array(test)
    scaler = StandardScaler().fit(E[~test])
    Z = scaler.transform(E)
    state = [STATE.get(x, "intact" if x in LINEAGE_OF else None) for x in labels]   # typed cells count as intact
    targets = {"state": (np.array(state, object), STATES),
               "lineage": (np.array([LINEAGE_OF.get(x) for x in labels], object), LINEAGES)}
    heads = {}
    for name, (y, names) in targets.items():
        known = np.array([v is not None for v in y])
        yi = np.array([names.index(v) if v is not None else -1 for v in y])
        clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
        clf.fit(Z[known & ~test], yi[known & ~test])
        heads[name] = clf
        P = np.zeros((int((known & test).sum()), len(names)))
        P[:, clf.classes_] = clf.predict_proba(Z[known & test])
        yt = yi[known & test]
        aucs = {c: roc_auc_score(yt == j, P[:, j]) for j, c in enumerate(names) if (yt == j).sum() >= 5}
        print(f"{name} head, held-out AUC:", ", ".join(f"{c} {v:.3f}" for c, v in aucs.items()))
    return scaler, heads


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="atlas_data/tiles")
    ap.add_argument("--objects", default="atlas_data/objects_classified")
    ap.add_argument("--maps", default="atlas_data/objects", help="folder with the <slide>_maps.npz of step 2")
    ap.add_argument("--embeddings", default="atlas_data/cell_embeddings")
    ap.add_argument("--regions", default="data/A/regions.parquet", help="Cohort A table (held-out = ranking slides)")
    ap.add_argument("--out", default="atlas_data/targets")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    held_out = set(pd.read_parquet(a.regions, columns=["slide"]).slide)
    scaler, heads = fit_cell_heads(a.embeddings, held_out)
    joblib.dump(dict(scaler=scaler, heads=heads, state=STATES, lineage=LINEAGES),
                os.path.join(a.out, "cell_heads.joblib"))

    for f in sorted(glob.glob(os.path.join(a.objects, "*.parquet"))):
        s = Path(f).stem
        o = pd.read_parquet(f)
        t = np.load(os.path.join(a.tiles, f"{s}.npz"), allow_pickle=True)
        maps = np.load(os.path.join(a.maps, f"{s}_maps.npz"))
        probs = np.zeros((len(o), len(STATES) + len(LINEAGES)), np.float32)
        emb_file = os.path.join(a.embeddings, f"{s}.npz")
        if os.path.exists(emb_file):
            z = np.load(emb_file, allow_pickle=True)
            idx = np.searchsorted(o.index.to_numpy(), z["obj_idx"])
            if len(idx):
                Z = scaler.transform(z["obj_emb"].astype(np.float32))
                for name, cols in (("state", slice(0, len(STATES))), ("lineage", slice(len(STATES), None))):
                    p = np.zeros((len(idx), len(STATES) if name == "state" else len(LINEAGES)))
                    p[:, heads[name].classes_] = heads[name].predict_proba(Z)
                    probs[idx, cols] = p
        o = o.reset_index(drop=True)
        rows = np.concatenate([o[["p_nuc", "area_um2", "touch", "dark_frac"]].to_numpy(np.float32), probs], 1)
        out = {}
        for (kind, j), q in o.groupby(["kind", "tile"]):
            key = f"{kind}{j}"
            out[f"{key}_xy"] = q[["x", "y"]].to_numpy(np.float32)
            out[f"{key}_v"] = rows[q.index.to_numpy()]
            out[f"{key}_bg"] = maps[key]
            if kind == "roi":
                labels, boxes = t["roi_lab"][j], t["roi_box"][j]
                out[f"{key}_rect"] = t["roi_rect"][j]
                out[f"{key}_elab"] = np.array(labels if labels is not None else [], object)
                out[f"{key}_ebox"] = boxes if boxes is not None else np.zeros((0, 4), np.float32)
        np.savez(os.path.join(a.out, f"{s}.npz"), names=np.array(COLUMNS, object), test=s in held_out, **out)
    print("targets written to", a.out)


if __name__ == "__main__":
    main()
