#!/usr/bin/env python
"""Which four regions would SmearLens read on each Cohort A slide, and how good are they?

For every slide, K = 4 regions are selected from the scores of scripts/evaluate.py (Cohort A, out of fold):
  top four   the four best non-overlapping regions;
  refined    the gamma*K best non-overlapping regions are re-read by the atlas, and the K with the lowest damaged
             share are kept (gamma = 2, 3, 4).
Measures, averaged over the selected regions of all slides and over seeds:
  counting-field share   share of selected regions inside an expert counting field (column `positive`);
  intact cells           atlas count of intact nucleated cells per region;
  atlas damaged share    (smudged + damaged) / (intact + smudged + damaged), 1 for regions without cells;
  sparse                 share of selected regions with fewer than 10 intact cells.
The paper's damage column comes from a separate cell probe that is not released, so it is not computed here.

Usage: python scripts/evaluate.py --data data --out results
       python scripts/evaluate_selection.py --data data --scores results/scores.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from smearlens.heads import damaged_share, no_cells, refine, shortlist

K = 4
PAPER = {"top four": {"intact cells": 42.5, "sparse": .166},
         "refined, gamma = 2": {"intact cells": 45.7, "sparse": .152},
         "refined, gamma = 3": {"intact cells": 46.8},
         "refined, gamma = 4": {"intact cells": 47.3}}


def select(score, xy, damaged, empty, gamma):
    short = shortlist(score, xy, K * max(gamma, 1))
    return short if gamma == 0 else short[refine(score[short], damaged[short], K, gamma, empty[short])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--scores", default="results/scores.npz", type=Path)
    a = ap.parse_args()
    t = pd.read_parquet(a.data / "A" / "regions.parquet")
    damaged, empty = damaged_share(t), no_cells(t)
    measures = {"counting-field share": t.positive.to_numpy(float), "intact cells": t["n intact"].to_numpy(float),
                "atlas damaged share": damaged, "sparse": (t["n intact"] < 10).to_numpy(float)}
    scores = np.load(a.scores)
    seeds = sorted(int(k.split("|")[1]) for k in scores.files if k.startswith("A>A|"))
    groups = [np.where(t.slide.to_numpy() == s)[0] for s in np.unique(t.slide)]
    xy = t[["x_um", "y_um"]].to_numpy(float)

    rows = []
    for gamma in (0, 2, 3, 4):
        name = "top four" if gamma == 0 else f"refined, gamma = {gamma}"
        per_seed = []
        for seed in seeds:
            s = scores[f"A>A|{seed}"]
            picked = np.concatenate([g[select(s[g], xy[g], damaged[g], empty[g], gamma)] for g in groups])
            per_seed.append({m: v[picked].mean() for m, v in measures.items()})
        row = {"selection": name, "regions read by the atlas": K * gamma, **pd.DataFrame(per_seed).mean().to_dict()}
        row.update({f"{m} (paper)": v for m, v in PAPER[name].items()})
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
