#!/usr/bin/env python
"""Frozen-encoder baselines on Cohort A: one encoder, one linear head, no slide context, no atlas.

The same recipe as the frozen comparators of the paper: raw embedding of the region, PCA-128 (fitted on every 4th
training region), class-balanced logistic regression (C = 0.1). Scored out of fold over the five slide folds of
Cohort A, each fold model on a random 80 % of the other folds, three seeds; per-slide AUC averaged over slides.

Any embedding saved next to the table works (DATA/A/<name>.npy, one row per region). The paper reports .882 for UNI
(class token, uni.npy) and .878 for DINOv3 ViT-L (class and mean patch token, dinov3_l.npy).

Usage: python scripts/evaluate_baselines.py --data data --encoders uni dinov3_l
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smearlens.heads import fit_head
from smearlens.metrics import mean_auc, recall_at

PAPER = {"uni": .882, "dinov3_l": .878}
PAPER_R20 = {"uni": .80, "dinov3_l": .79}


def out_of_fold(X, y, fold, seed):
    rng = np.random.default_rng(seed)
    score = np.full(len(y), np.nan)
    for f in np.unique(fold):
        train = rng.choice(np.where(fold != f)[0], int(0.8 * (fold != f).sum()), replace=False)
        score[fold == f] = fit_head([X], y, (128,), train, seed).score(X[fold == f])
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--encoders", nargs="+", default=["uni", "dinov3_l"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/baselines", type=Path, help="per-region scores: <out>/<encoder>.npz")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(a.data / "A" / "regions.parquet")
    y, fold, slides = t.positive.to_numpy(bool), t.fold.to_numpy(), t.slide.to_numpy()
    rows = []
    for name in a.encoders:
        X = np.load(a.data / "A" / f"{name}.npy").astype(np.float32)
        scores = [out_of_fold(X, y, fold, seed) for seed in range(a.seeds)]
        aucs = [mean_auc(s, y, slides) for s in scores]
        np.savez(a.out / f"{name}.npz", **{f"seed {s}": v for s, v in enumerate(scores)})  # rows of regions.parquet
        rows.append({"encoder": name, "AUC (A > A)": np.mean(aucs), "SD over seeds": np.std(aucs),
                     "paper": PAPER.get(name, np.nan), "R@20": np.mean([recall_at(s, y, slides) for s in scores]),
                     "R@20 paper": PAPER_R20.get(name, np.nan)})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
