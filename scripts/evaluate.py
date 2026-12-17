#!/usr/bin/env python
"""Evaluate SmearLens ranking: train at one cohort, test at every cohort (per-slide AUC).

The paper reports these AUCs for training at A (A -> A, B, C) and for all nine train/test directions.

Reads one folder per cohort (format: docs/data.md):
    DATA/A/regions.parquet, DATA/A/uni.npy, DATA/A/dinov3_l.npy        (Cohort A is required)
    DATA/B/...,  DATA/C/...                                             (optional; not public)

Protocol:
  - Expert-guided heads are trained at one cohort. In domain they are scored out of fold (column `fold`);
    for the other cohorts one model per seed is fitted on a random 80 % of the training cohort.
  - The atlas-guided head h_pi is always trained at Cohort A on the atlas pseudo-labels (out of fold at A).
  - beta comes from cross-validation on the training cohort only (values of the paper in scripts/beta_cv.csv).
  - Metric: AUC within each slide, averaged over slides (rows with valid == False are not evaluated), three seeds.

Usage: python scripts/evaluate.py --data data [--seeds 3] [--jobs 3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from smearlens.heads import (fit_atlas_head, fit_expert_heads, fuse, l2_normalise, lift, neighbours, view_inputs,
                             view_score, VIEWS)
from smearlens.metrics import mean_auc, recall_at

HERE = Path(__file__).resolve().parent
PAPER = {"A>A": .918, "A>B": .802, "A>C": .815, "B>A": .842, "B>B": .817, "B>C": .771,
         "C>A": .895, "C>B": .832, "C>C": .836}
PAPER_R20 = {"A>A": .88, "A>B": .61, "A>C": .57}       # reported for A training only
# Component ablation of the paper: A-trained directions, and the means over the three in-domain and six cross-cohort
# directions.
ABLATION = {"full": {"A>A": .918, "A>B": .802, "A>C": .815, "in-domain": .857, "cross-cohort": .826},
            "no_lifting": {"A>A": .918, "A>B": .794, "A>C": .815, "in-domain": .855, "cross-cohort": .822},
            "no_neighbours": {"A>A": .914, "A>B": .776, "A>C": .815, "in-domain": .834, "cross-cohort": .811}}


def load_cohort(folder, use_neighbours=True):
    t = pd.read_parquet(folder / "regions.parquet")
    F = {v: np.load(folder / f"{v}.npy").astype(np.float32) for v in VIEWS}
    # The paper fitted h_pi on a first extraction of the UNI features (cosine 0.99997 to uni.npy).
    first = folder / "uni_first.npy"
    F["uni_h_pi"] = np.load(first).astype(np.float32) if first.exists() else F["uni"]
    slides = t.slide.to_numpy()
    nb = neighbours(t[["x_um", "y_um"]].to_numpy(float), slides, float(t.region_um.iloc[0]))
    if not use_neighbours:  # every region alone: context = the region itself, lifting does nothing
        nb = [np.zeros(0, int) for _ in nb]
    return dict(table=t, F=F, slides=slides, nb=nb, y=t.positive.to_numpy(bool), valid=t.valid.to_numpy(bool),
                fold=t.fold.to_numpy())


def atlas_head_scores(C, seed):
    """h_pi trained at Cohort A: out of fold at A (80 % of the training folds), one 80 % model for the others."""
    A = C["A"]
    X, y, fold = l2_normalise(A["F"]["uni_h_pi"]), A["table"].pseudo.to_numpy(bool), A["fold"]
    rng = np.random.default_rng(seed)
    out = {"A": np.full(len(y), np.nan)}
    for f in np.unique(fold):
        train = rng.choice(np.where(fold != f)[0], int(0.8 * (fold != f).sum()), replace=False)
        out["A"][fold == f] = fit_atlas_head(X, y, train, seed).score(l2_normalise(X[fold == f]))
    head = fit_atlas_head(X, y, rng.choice(len(y), int(0.8 * len(y)), replace=False), seed)
    for k in C:
        if k != "A":
            out[k] = head.score(l2_normalise(C[k]["F"]["uni_h_pi"]))
    return out


def fused_scores(expert, T, h_pi):
    h = [view_score(heads, *view_inputs(T["F"], T["slides"], T["nb"], v), T["slides"])
         for heads, v in zip(expert, VIEWS)]
    return fuse(h[0], h[1], h_pi, T["slides"])[2]


def run(C, source, seed, h_pi, betas):
    S = C[source]

    def beta(outer):  # outer fold of the training-cohort cross-validation; -1 = model for the other cohorts
        b = betas[(betas.train_cohort == source) & (betas.seed == seed) & (betas.outer == outer)]
        return float(b.beta.iloc[0])

    scores = {source: np.full(len(S["y"]), np.nan)}
    for f in np.unique(S["fold"]):
        train = np.where((S["fold"] != f) & S["valid"])[0]
        expert = fit_expert_heads(S["F"], S["slides"], S["nb"], S["y"], train, seed)
        test = S["fold"] == f
        scores[source][test] = lift(fused_scores(expert, S, h_pi[source]), S["nb"], beta(f))[test]
    rng = np.random.default_rng(seed)
    train = rng.choice(len(S["y"]), int(0.8 * len(S["y"])), replace=False)
    expert = fit_expert_heads(S["F"], S["slides"], S["nb"], S["y"], train[S["valid"][train]], seed)
    for k in C:
        if k != source:
            scores[k] = lift(fused_scores(expert, C[k], h_pi[k]), C[k]["nb"], beta(-1))
    return source, seed, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=None, type=Path,
                    help="output folder (default: results, or results/<variant> for --no-lifting / --no-neighbours)")
    ap.add_argument("--no-neighbours", action="store_true",
                    help="give no region any neighbour, so no score depends on where the other candidates lie "
                         "(paper ablation: w/o context and lifting)")
    ap.add_argument("--no-lifting", action="store_true", help="beta = 0 (paper ablation: w/o neighbourhood lifting)")
    a = ap.parse_args()
    variant = "no_neighbours" if a.no_neighbours else "no_lifting" if a.no_lifting else "full"
    a.out = a.out or (Path("results") if variant == "full" else Path("results") / variant)

    C = {k: load_cohort(a.data / k, not a.no_neighbours) for k in "ABC" if (a.data / k / "regions.parquet").exists()}
    if "A" not in C:
        raise SystemExit(f"Cohort A not found in {a.data}/A (see docs/data.md)")
    for k, T in C.items():
        print(f"Cohort {k}: {len(T['y'])} regions, {len(set(T['slides']))} slides, "
              f"{int(T['y'][T['valid']].sum())} positives", flush=True)
    betas = pd.read_csv(HERE / "beta_cv.csv")
    if a.no_lifting:
        betas["beta"] = 0.0
    h_pi = {seed: atlas_head_scores(C, seed) for seed in range(a.seeds)}
    jobs = [delayed(run)(C, src, seed, h_pi[seed], betas) for src in C for seed in range(a.seeds)]
    results = Parallel(n_jobs=a.jobs, verbose=0)(jobs)

    scores = {(src, k, seed): s for src, seed, out in results for k, s in out.items()}
    rows = []
    for src in C:
        for k, T in C.items():
            masked = [np.where(T["valid"], scores[(src, k, s)], np.nan) for s in range(a.seeds)]
            aucs = [mean_auc(m, T["y"], T["slides"]) for m in masked]
            r20 = [recall_at(m, T["y"], T["slides"]) for m in masked]
            rows.append({"train > test": f"{src}>{k}", "AUC": np.mean(aucs), "SD over seeds": np.std(aucs),
                         "paper": (PAPER if variant == "full" else ABLATION[variant]).get(f"{src}>{k}", np.nan),
                         "R@20": np.mean(r20),
                         "R@20 paper": PAPER_R20.get(f"{src}>{k}", np.nan) if variant == "full" else np.nan})
    table = pd.DataFrame(rows)
    print(f"variant: {variant}")
    print(table.round(3).to_string(index=False))
    if set(C) == set("ABC"):
        same = table["train > test"].str[0] == table["train > test"].str[-1]
        for name, m in (("in-domain", same), ("cross-cohort", ~same)):
            print(f"{name} mean AUC {table.AUC[m].mean():.3f} (paper {ABLATION[variant][name]:.3f})")
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "evaluation.csv", index=False)
    np.savez(a.out / "scores.npz", **{f"{src}>{k}|{seed}": v for (src, k, seed), v in scores.items()})
    print(f"scores of every region saved to {a.out / 'scores.npz'} (input of scripts/evaluate_selection.py)")


if __name__ == "__main__":
    main()
