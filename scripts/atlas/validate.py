#!/usr/bin/env python
"""Atlas step 7: check an atlas against the consensus cells of the held-out slides.

Uses the expert rectangles of the held-out slides (the labelled ranking slides of Cohort A), where every cell is boxed:
  - damaged-cell AUC: smudged or damaged versus intact cells, scored by the smudge + damaged maps at the cell;
  - lineage AUC: mean over the six lineage groups of intact cells (one group versus the rest);
  - detection: a peak of the intact, smudge, damaged or unfit maps is a hit when an unmatched expert nucleated cell
    lies within 6 um (greedy, nearest first); precision and recall pooled over all rectangles;
  - counts: per rectangle with at least 10 cells, Spearman correlation of the intact count and of the damaged share
    with the expert values.

Usage: python scripts/atlas/validate.py --atlas weights/smearlens_atlas.pt --tiles atlas_data/tiles
       --targets atlas_data/targets --regions data/A/regions.parquet
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from smearlens import atlas as atlas_lib
from smearlens.atlas import CELL_CLASSES, STRIDE
from smearlens.atlas_training import LINEAGE, TILE_UM, TrainingTiles, cell_state, make_sample

PAPER = {"damaged-cell AUC": .943, "lineage AUC": .933, "detection precision": .954, "detection recall": .915,
         "intact count rho": .99, "damaged share rho": .89}
STATES = [CELL_CLASSES.index(c) for c in ("intact", "smudge", "damaged", "unfit")]


def match(px, py, ex, ey, radius_px):
    """Greedy one-to-one matching of detections to expert cells, nearest pairs first."""
    if not len(px) or not len(ex):
        return 0
    d = np.hypot(px[:, None] - ex[None], py[:, None] - ey[None])
    pairs = sorted(zip(*np.nonzero(d <= radius_px)), key=lambda ij: d[ij])
    used_p, used_e, hits = set(), set(), 0
    for i, j in pairs:
        if i not in used_p and j not in used_e:
            used_p.add(i)
            used_e.add(j)
            hits += 1
    return hits


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--atlas", default="weights/smearlens_atlas.pt")
    ap.add_argument("--tiles", default="atlas_data/tiles")
    ap.add_argument("--targets", default="atlas_data/targets")
    ap.add_argument("--regions", default="data/A/regions.parquet", help="Cohort A table (its slides are held out)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    net = atlas_lib.load(a.atlas, a.device)
    held_out = set(pd.read_parquet(a.regions, columns=["slide"]).slide)
    data = TrainingTiles(a.tiles, a.targets, held_out, held_out_set=True)

    cells, rects = [], []
    for f, key in data.rectangles:
        tile = data.load(f, key)
        x = make_sample(tile, atlas_lib.ATLAS_UM, 0, full=True)[0]
        with torch.autocast("cuda", dtype=torch.float16, enabled=a.device.startswith("cuda")):
            logits = net(x[None].to(a.device))[0]
        p = torch.sigmoid(logits.float())[0]
        gh, gw = p.shape[1:]
        sx, sy = tile["im"].shape[1] / (gw * STRIDE), tile["im"].shape[0] / (gh * STRIDE)

        # probabilities at every expert cell (highest value in its 3 x 3 neighbourhood)
        near = F.max_pool2d(p[None], 3, 1, 1)[0].cpu().numpy()
        for label, b in zip(tile["elab"], tile["ebox"]):
            ix, iy = int((b[0] + b[2]) / 2 / (sx * STRIDE)), int((b[1] + b[3]) / 2 / (sy * STRIDE))
            if 0 <= ix < gw and 0 <= iy < gh:
                cells.append({"label": label, **{c: near[j, iy, ix] for j, c in enumerate(CELL_CLASSES)}})

        # detections inside the rectangle
        state = p[STATES]
        best, kind = state.max(0)
        peaks = ((best == F.max_pool2d(best[None, None], 3, 1, 1)[0, 0]) & (best > 0.5)).cpu().numpy()
        kind = kind.cpu().numpy()
        ys, xs = np.nonzero(peaks)
        px, py = (xs + 0.5) * STRIDE * sx, (ys + 0.5) * STRIDE * sy
        r = tile["rect"]
        inside = (px >= r[0]) & (px < r[2]) & (py >= r[1]) & (py < r[3])
        px, py, pk = px[inside], py[inside], kind[ys, xs][inside]
        labels = np.array(tile["elab"])
        boxes = np.array(tile["ebox"], np.float32).reshape(-1, 4)
        states = np.array([cell_state(x) for x in labels], object)
        nucleated = states != None                                                    # noqa: E711
        ex, ey = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        ex, ey, states = ex[nucleated], ey[nucleated], states[nucleated]
        rects.append({"n_pred": len(px), "n_expert": len(ex), "hits": match(px, py, ex, ey, 6.0 / TILE_UM),
                      "pred_intact": (pk == 0).sum(), "expert_intact": (states == "intact").sum(),
                      "pred_damaged": np.isin(pk, [1, 2]).sum() / max(1, len(px)),
                      "expert_damaged": np.isin(states, ["smudge", "damaged"]).sum() / max(1, len(ex))})

    C, R = pd.DataFrame(cells), pd.DataFrame(rects)
    st = C.label.map(cell_state)
    m = st.isin(["intact", "smudge", "damaged"])
    result = {"damaged-cell AUC": roc_auc_score(st[m] != "intact", (C.smudge + C.damaged)[m])}
    intact_typed = (st == "intact") & C.label.isin([x for g, ls in LINEAGE.items() if g != "megakaryocyte" for x in ls])
    result["lineage AUC"] = np.mean([roc_auc_score(C.label[intact_typed].isin(ls), C[g][intact_typed])
                                     for g, ls in LINEAGE.items() if g != "megakaryocyte"])
    result["detection precision"] = R.hits.sum() / R.n_pred.sum()
    result["detection recall"] = R.hits.sum() / R.n_expert.sum()
    big = R[R.n_expert >= 10]
    result["intact count rho"] = spearmanr(big.pred_intact, big.expert_intact)[0]
    result["damaged share rho"] = spearmanr(big.pred_damaged, big.expert_damaged)[0]

    print(f"{R.shape[0]} expert rectangles, {int(R.n_expert.sum())} nucleated cells, "
          f"{len({f for f, _ in data.rectangles})} slides")
    print(pd.DataFrame({"this atlas": result, "paper": PAPER}).round(3).to_string())


if __name__ == "__main__":
    main()
