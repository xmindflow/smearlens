#!/usr/bin/env python
"""Train the SmearLens heads on one cohort folder (format: docs/data.md) and save them.

beta is chosen by cross-validation on the same cohort: out-of-fold fused scores over the folds of the table, then the
beta in {0, .25, .5, .75, 1} with the highest mean per-slide AUC. The released heads were trained this way on all
182 Cohort A slides (beta = .25):

    python scripts/train_heads.py --data data/A --out weights/smearlens_heads.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smearlens.heads import (VIEWS, SmearLensHeads, fit_atlas_head, fit_expert_heads, fuse, l2_normalise, neighbours,
                             select_beta, view_inputs, view_score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with regions.parquet, uni.npy, dinov3_l.npy")
    ap.add_argument("--out", type=Path, default=Path("weights/smearlens_heads.npz"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t = pd.read_parquet(a.data / "regions.parquet")
    F = {v: np.load(a.data / f"{v}.npy").astype(np.float32) for v in VIEWS}
    slides, y, valid, fold = t.slide.to_numpy(), t.positive.to_numpy(bool), t.valid.to_numpy(bool), t.fold.to_numpy()
    pseudo = t.pseudo.to_numpy(bool)
    nb = neighbours(t[["x_um", "y_um"]].to_numpy(float), slides, float(t.region_um.iloc[0]))
    print(f"{len(t)} regions, {len(set(slides))} slides, {int(y.sum())} counting-field regions, "
          f"{int(pseudo.sum())} pseudo-labels", flush=True)

    fused_oof = np.full(len(t), np.nan)
    for f in np.unique(fold):
        train = np.where((fold != f) & valid)[0]
        expert = fit_expert_heads(F, slides, nb, y, train, a.seed)
        h = [view_score(heads, *view_inputs(F, slides, nb, v), slides) for heads, v in zip(expert, VIEWS)]
        h_pi = fit_atlas_head(F["uni"], pseudo, train, a.seed).score(l2_normalise(F["uni"]))
        fused_oof[fold == f] = fuse(h[0], h[1], h_pi, slides)[2][fold == f]
        print(f"fold {f} done", flush=True)
    beta = select_beta(fused_oof, y, slides, nb, valid)
    print(f"beta chosen by cross-validation: {beta}", flush=True)

    rows = np.where(valid)[0]
    expert = fit_expert_heads(F, slides, nb, y, rows, a.seed)
    atlas_head = fit_atlas_head(F["uni"], pseudo, rows, a.seed)
    info = f"trained on {a.data.name}: {len(set(slides))} slides, {len(t)} regions, seed {a.seed}, beta by CV"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    SmearLensHeads(expert, atlas_head, beta, info).save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
