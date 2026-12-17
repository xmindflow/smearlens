"""Evaluation: AUC within each slide, averaged over slides; reproducible slide folds."""
from __future__ import annotations

import zlib

import numpy as np


def slide_fold(slide: str, k: int = 5) -> int:
    """Fold of a slide: crc32 of its id modulo k (stable across Python runs, unlike hash())."""
    return zlib.crc32(slide.encode()) % k


def per_slide_auc(score, y, slides) -> dict:
    """AUC of every slide that has both positive and negative regions; NaN scores are ignored."""
    from sklearn.metrics import roc_auc_score
    score, y, slides = np.asarray(score, float), np.asarray(y, bool), np.asarray(slides)
    out = {}
    for s in np.unique(slides):
        m = (slides == s) & np.isfinite(score)
        if 0 < y[m].sum() < m.sum():
            out[s] = float(roc_auc_score(y[m], score[m]))
    return out


def mean_auc(score, y, slides) -> float:
    v = per_slide_auc(score, y, slides)
    return float(np.mean(list(v.values()))) if v else float("nan")


def recall_at(score, y, slides, top=0.2) -> float:
    """R@20: share of a slide's positive regions among its top 20% of candidates by score, averaged over the slides
    that have both positive and negative regions; NaN scores are ignored."""
    score, y, slides = np.asarray(score, float), np.asarray(y, bool), np.asarray(slides)
    out = []
    for s in np.unique(slides):
        m = (slides == s) & np.isfinite(score)
        if 0 < y[m].sum() < m.sum():
            rank = np.empty(m.sum())
            rank[np.argsort(-score[m], kind="stable")] = np.arange(m.sum())
            out.append(float((rank[y[m]] < top * m.sum()).mean()))
    return float(np.mean(out)) if out else float("nan")
