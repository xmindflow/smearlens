"""Region scale of SmearLens: how every candidate region of a slide is scored.

Every candidate region r of a slide S is embedded by two frozen encoders (views): UNI and DINOv3.

Expert-guided heads. For each view m:
    x_m(r)  = embedding, L2-normalised, then standardised within the slide
    c_m(r)  = mean of x_m over the neighbourhood N(r), standardised within the slide
    h_m(r)  = mean within-slide rank of nine linear heads on [PCA_p x_m(r), PCA_q c_m(r)],
              p in {16, 32, 64}, q in {8, 16, 32}, each a class-balanced logistic regression (C = 0.1)
    h_sup(r) = (h_1(r) + h_2(r)) / 2
N(r) holds the candidates of the same slide whose centres lie within two region widths of r.

Atlas-guided head. h_pi is a logistic regression on PCA-128 of the L2-normalised UNI embedding, trained on
the atlas pseudo-labels pi(r) (`pseudo_labels`).

Fusion and lifting. R_S is the within-slide percentile rank.
    alpha_S = 2 rho / (1 + rho), rho = Spearman(h_1, h_2) over the candidates of S (0 if negative or undefined)
    s(r)    = R_S( alpha_S R_S(h_sup)(r) + (1 - alpha_S) R_S(h_pi)(r) )
    s'(r)   = s(r) + beta * max(0, mean of s over N(r) - s(r))

Refinement. The atlas measures the gamma*K best non-overlapping regions by s'; the K with the lowest damaged
share are read (empty regions have b = 1, so they come last).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

VIEWS = ("uni", "dinov3_l")
PCA_REGION = (16, 32, 64)
PCA_CONTEXT = (8, 16, 32)
PCA_ATLAS = 128
C_LOGREG = 0.1
BETA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
GAMMA = 2
REGION_UM = 193.2        # side of a candidate region (176 um at Cohort C)
T_N = 78.5               # pseudo-labels: typical number of nucleated cells per region (Cohort A counting fields)
T_B = 0.148              # pseudo-labels: largest damaged share (Cohort A counting fields)
FILE_FORMAT = "smearlens-heads-1"


# ---------------------------------------------------------------------------------------------------- basic steps
def l2_normalise(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def standardise_per_slide(X, slides):
    """Zero mean and unit variance of every feature within each slide."""
    X = np.array(X, dtype=np.float32, copy=True)
    for s in np.unique(slides):
        m = slides == s
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return X


def rank_per_slide(x, slides):
    """Percentile rank within each slide (R_S)."""
    return pd.Series(np.asarray(x, float)).groupby(np.asarray(slides)).rank(pct=True).to_numpy()


def neighbours(xy, slides, region_um=REGION_UM):
    """N(r) for every region: indices of the other regions of the slide within two region widths."""
    from scipy.spatial import cKDTree
    xy, slides = np.asarray(xy, float), np.asarray(slides)
    out = [None] * len(xy)
    for s in np.unique(slides):
        idx = np.where(slides == s)[0]
        tree = cKDTree(xy[idx])
        for i, near in zip(idx, tree.query_ball_point(xy[idx], 2 * region_um + 1e-3)):
            out[i] = np.array([j for j in idx[near] if j != i], int)
    return out


def neighbour_mean(v, nb):
    """Mean over N(r); a region without neighbours keeps its own value."""
    return np.stack([v[n].mean(0) if len(n) else v[i] for i, n in enumerate(nb)])


def view_inputs(F, slides, nb, view):
    """The region input x_m and the context input c_m of one view."""
    x = standardise_per_slide(l2_normalise(F[view]), slides)
    return x, standardise_per_slide(neighbour_mean(x, nb), slides)


def agreement_weight(h1, h2, slides):
    """alpha_S of every region: Spearman-Brown reliability of the two view rankings within its slide."""
    from scipy.stats import spearmanr
    slides = np.asarray(slides)
    alpha = np.zeros(len(slides))
    for s in np.unique(slides):
        m = slides == s
        rho = 0.0
        if m.sum() > 1 and np.ptp(h1[m]) > 0 and np.ptp(h2[m]) > 0:
            rho = spearmanr(h1[m], h2[m])[0]
            rho = rho if np.isfinite(rho) and rho > 0 else 0.0
        alpha[m] = 2 * rho / (1 + rho)
    return alpha


def fuse(h1, h2, h_pi, slides):
    """Fusion: returns R_S(h_sup), alpha_S and the fused score s."""
    h_sup = rank_per_slide((np.asarray(h1) + np.asarray(h2)) / 2, slides)
    alpha = agreement_weight(h1, h2, slides)
    s = rank_per_slide(alpha * h_sup + (1 - alpha) * rank_per_slide(h_pi, slides), slides)
    return h_sup, alpha, s


def lift(s, nb, beta):
    """Lifting: raise a region towards the mean of its neighbourhood, never lower it."""
    s = np.asarray(s, float)
    return s + beta * np.maximum(0.0, neighbour_mean(s, nb) - s) if beta > 0 else s


# ---------------------------------------------------------------------------------------------- atlas quantities
def damaged_share(t):
    """b(r) = (smudged + damaged) / (intact + smudged + damaged); 1 for a region without nucleated cells."""
    bad = (t["n smudge"] + t["n damaged"]).to_numpy(float)
    n = t["n intact"].to_numpy(float) + bad
    return np.where(n > 0, bad / np.maximum(n, 1), 1.0)


def pseudo_labels(t, t_n=T_N, t_b=T_B):
    """Atlas pseudo-labels pi(r) of the regions of ONE slide.

    A region is a pseudo counting field when it is in focus (focus >= slide 25th percentile), not thick
    (unresolved stain <= slide median), not mostly glass (<= 0.6), has at least 8 intact cells, a damaged share of
    at most t_b and between 0.5 t_n and 1.5 t_n nucleated cells."""
    ok_image = ((t["d focus"] >= t["d focus"].quantile(0.25)) & (t["d unresolved"] <= t["d unresolved"].median())
                & (t["d glass"] <= 0.6))
    n = t["n intact"] + t["n smudge"] + t["n damaged"] + t["n unfit"]
    ok_cells = (t["n intact"] >= 8) & (damaged_share(t) <= t_b) & (n >= 0.5 * t_n) & (n <= 1.5 * t_n)
    return (ok_image & ok_cells).to_numpy()


def pseudo_labels_all(regions):
    """pseudo_labels for a table with a 'slide' column."""
    out = np.zeros(len(regions), bool)
    for _, idx in regions.groupby("slide").indices.items():
        out[idx] = pseudo_labels(regions.iloc[idx])
    return out


# ---------------------------------------------------------------------------------------------------------- heads
@dataclass
class LinearHead:
    """score = w . [PCA_1(X_1), PCA_2(X_2), ...] + b, stored as plain arrays."""
    pcas: list          # (mean, components) for every input block
    w: np.ndarray
    b: float

    def score(self, *blocks):
        z = [(np.asarray(X, np.float32) - m) @ c.T for X, (m, c) in zip(blocks, self.pcas)]
        return np.hstack(z) @ self.w + self.b


def fit_head(blocks, y, sizes, rows=None, seed=0):
    """PCA per input block (fitted on every 4th training row), then class-balanced logistic regression."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    rows = np.arange(len(y)) if rows is None else np.asarray(rows)
    pcas, z = [], []
    for X, n in zip(blocks, sizes):
        sub = X[rows][::4]
        p = PCA(min(n, *sub.shape), random_state=seed).fit(sub)
        pcas.append((p.mean_.astype(np.float32), p.components_.astype(np.float32)))
        z.append(p.transform(X[rows]))
    lr = LogisticRegression(C=C_LOGREG, class_weight="balanced", max_iter=3000).fit(np.hstack(z), np.asarray(y)[rows])
    return LinearHead(pcas, lr.coef_[0], float(lr.intercept_[0]))


def fit_view(x, c, y, rows=None, seed=0):
    """The nine heads of one view (fixed PCA grid; no size is selected)."""
    return [fit_head([x, c], y, (p, q), rows, seed) for p in PCA_REGION for q in PCA_CONTEXT]


def view_score(heads, x, c, slides):
    """h_m: mean within-slide rank of the nine heads."""
    return np.mean([rank_per_slide(h.score(x, c), slides) for h in heads], 0)


def fit_expert_heads(F, slides, nb, y, rows=None, seed=0):
    """Expert-guided heads of both views. The context uses every candidate of a slide (no labels needed);
    only `rows` enter the fit."""
    return [fit_view(*view_inputs(F, slides, nb, v), np.asarray(y, bool), rows, seed) for v in VIEWS]


def fit_atlas_head(uni, pseudo, rows=None, seed=0):
    """h_pi: PCA-128 of L2-normalised UNI, logistic regression on the atlas pseudo-labels."""
    return fit_head([l2_normalise(uni)], np.asarray(pseudo, bool), (PCA_ATLAS,), rows, seed)


def score_regions(expert, atlas_head, F, slides, nb, beta):
    """All scores of SmearLens for the candidates of one or more slides."""
    h = [view_score(heads, *view_inputs(F, slides, nb, v), slides) for heads, v in zip(expert, VIEWS)]
    h_pi = atlas_head.score(l2_normalise(F["uni"]))
    h_sup, alpha, s = fuse(h[0], h[1], h_pi, slides)
    return {"h_sup": h_sup, "h_pi": h_pi, "alpha": alpha, "fused": s, "smearlens": lift(s, nb, beta)}


def select_beta(fused_oof, y, slides, nb, valid=None, grid=BETA_GRID):
    """beta with the highest mean per-slide AUC of the lifted out-of-fold scores (ties: the smaller beta)."""
    from .metrics import mean_auc
    v = np.ones(len(y), bool) if valid is None else np.asarray(valid, bool)
    y, slides = np.asarray(y), np.asarray(slides)
    best, best_auc = grid[0], -1.0
    for beta in grid:
        auc = mean_auc(lift(fused_oof, nb, beta)[v], y[v], slides[v])
        if auc > best_auc + 1e-12:
            best, best_auc = beta, auc
    return float(best)


def shortlist(scores, xy, n, region_um=REGION_UM):
    """Indices of the n best regions by score, skipping any region whose square overlaps one already taken.
    Squares that only touch (less than 1% of a side, as on the default lattice) do not count as overlapping."""
    xy = np.asarray(xy, float)
    taken = []
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if all(np.abs(xy[i] - xy[j]).max() >= 0.99 * region_um for j in taken):
            taken.append(i)
            if len(taken) == n:
                break
    return np.array(taken, int)


def no_cells(t):
    """True for a region in which the atlas found no intact, smudged or damaged cell."""
    return ((t["n intact"] + t["n smudge"] + t["n damaged"]).to_numpy(float) == 0)


def refine(scores, damaged, k, gamma=GAMMA, empty=None):
    """Indices of the K regions with the lowest damaged share among the gamma*K best.

    Ties keep the score order. A region without cells has damaged share 1, like a region whose cells are all damaged;
    with `empty` given, such a region comes after every region with cells, so it is kept only if fewer than K regions
    contain cells. On Cohort A this changes no selection."""
    top = np.argsort(-np.asarray(scores), kind="stable")[: gamma * k]
    empty = np.zeros(len(scores), bool) if empty is None else np.asarray(empty, bool)
    return top[np.lexsort((empty[top], np.asarray(damaged)[top]))[:k]]


# ------------------------------------------------------------------------------------------ trained model on disk
@dataclass
class SmearLensHeads:
    """The trained heads: nine heads per view, the atlas-guided head and beta."""
    expert: list
    atlas: LinearHead
    beta: float
    info: str = ""

    def scores(self, F, slides, xy, region_um=REGION_UM):
        """F: {"uni": (n, 1024), "dinov3_l": (n, 2048)}; slides: (n,) ids; xy: (n, 2) region centres in um."""
        slides = np.asarray(slides)
        return score_regions(self.expert, self.atlas, F, slides, neighbours(xy, slides, region_um), self.beta)

    def save(self, path):
        d = {"format": np.array(FILE_FORMAT), "beta": np.float64(self.beta), "info": np.array(self.info)}
        for i, heads in enumerate(self.expert):
            for j, h in enumerate(heads):
                d |= _head_arrays(h, f"view{i}_head{j}_")
        d |= _head_arrays(self.atlas, "atlas_")
        np.savez(path, **d)

    @staticmethod
    def load(path):
        d = dict(np.load(path, allow_pickle=False))
        if str(d.get("format", "")) != FILE_FORMAT:
            raise ValueError(f"{path} is not a SmearLens heads file ({FILE_FORMAT})")
        n_heads = len(PCA_REGION) * len(PCA_CONTEXT)
        expert = [[_head_from(d, f"view{i}_head{j}_", 2) for j in range(n_heads)] for i in range(len(VIEWS))]
        return SmearLensHeads(expert, _head_from(d, "atlas_", 1), float(d["beta"]), str(d["info"]))


def _head_arrays(h, key):
    d = {key + "w": h.w, key + "b": np.float64(h.b)}
    for k, (m, c) in enumerate(h.pcas):
        d |= {f"{key}pca{k}_mean": m, f"{key}pca{k}_components": c}
    return d


def _head_from(d, key, n_blocks):
    pcas = [(d[f"{key}pca{k}_mean"], d[f"{key}pca{k}_components"]) for k in range(n_blocks)]
    return LinearHead(pcas, d[key + "w"], float(d[key + "b"]))
