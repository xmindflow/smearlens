"""SmearLens on one whole slide.

1. Candidate regions: 193.2 um squares on a lattice over the tissue.
2. Both encoders embed every candidate; the heads give the fused and lifted score s' (smearlens/heads.py).
3. The atlas measures the gamma*K best non-overlapping candidates at 0.46 um/px; the K with the lowest damaged
   share are selected.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import atlas as atlas_lib
from . import slide as slide_lib
from .heads import GAMMA, REGION_UM, SmearLensHeads, damaged_share, no_cells, refine, shortlist


class SlideReader:
    """Reads many crops of one slide in parallel (one OpenSlide handle per thread)."""

    def __init__(self, path, mpp, workers=8):
        self.handles = [slide_lib.open_slide(path) for _ in range(workers)]
        self.pool = ThreadPoolExecutor(workers)
        self.mpp = mpp

    def read(self, centres, size_um, out_px):
        jobs = [(self.handles[i % len(self.handles)], x, y) for i, (x, y) in enumerate(centres)]
        crops = self.pool.map(lambda j: slide_lib.read_square(j[0], j[1], j[2], size_um, out_px, self.mpp), jobs)
        return np.stack(list(crops))

    def close(self):
        self.pool.shutdown()


def score_slide(path, heads: SmearLensHeads, atlas_path, k=4, gamma=GAMMA, step_um=REGION_UM, mpp=None,
                device="cuda", encoders=None, batch=64, cells=False):
    """Score every candidate region of a slide and select K regions to read.

    Returns a table with one row per candidate: centre (x_um, y_um), the scores h_sup, h_pi, alpha, fused and
    smearlens (s'), the atlas measurements of the gamma*K short-listed regions, and `selected` for the K regions.
    With cells=True, also a table of the nucleated cells found by the atlas in the K selected regions."""
    from .encoders import Encoders
    slide = slide_lib.open_slide(path)
    mpp = slide_lib.pixel_size(slide, mpp)
    img = slide_lib.overview(slide, mpp)
    xy = slide_lib.tissue_lattice(img, slide_lib.OVERVIEW_UM, step_um=step_um)
    if len(xy) == 0:
        raise ValueError(f"no tissue found in {path}")

    reader = SlideReader(path, mpp)
    encoders = encoders or Encoders(device)
    feats = []
    for b in range(0, len(xy), batch):
        feats.append(encoders(reader.read(xy[b:b + batch], slide_lib.ENCODER_UM, 224)))
    F = {v: np.concatenate([f[v] for f in feats]).astype(np.float32) for v in feats[0]}
    table = pd.DataFrame({"x_um": xy[:, 0], "y_um": xy[:, 1]})
    for name, value in heads.scores(F, np.zeros(len(xy), int), xy).items():
        table[name] = value

    # refinement: the atlas reads the gamma*K best non-overlapping regions at full resolution
    short = shortlist(table.smearlens.to_numpy(), xy, gamma * k)
    net = atlas_lib.load(atlas_path, device)
    crops = reader.read(xy[short], atlas_lib.crop_px(REGION_UM) * atlas_lib.ATLAS_UM, atlas_lib.crop_px(REGION_UM))
    reader.close()
    measured = pd.DataFrame(atlas_lib.measure_regions(net, crops, REGION_UM, device), index=table.index[short])
    measured["damaged share"] = damaged_share(measured)
    table = table.join(measured)
    table["shortlisted"] = table.index.isin(table.index[short])
    chosen = refine(table.smearlens.to_numpy()[short], measured["damaged share"].to_numpy(), k, gamma,
                    empty=no_cells(measured))
    keep = short[chosen]
    table["selected"] = table.index.isin(table.index[keep])
    if not cells:
        return table
    return table, cell_table(net, crops[chosen], xy[keep], device)


def cell_table(net, crops, centres, device):
    """The nucleated cells inside each region, in slide micrometres (crops as read for the atlas).

    A cell is kept when its grid cell lies in the same counting window as in atlas.measure_regions. Each cell gets one
    state here, while the region counts find peaks per class, so the two can differ by a few cells."""
    half_px = crops.shape[1] / 2
    i0, i1 = atlas_lib.counting_window(REGION_UM)
    rows = []
    for i, x, y, state, p_state, lineage, p_lineage in atlas_lib.nucleated_cells(net, crops, device):
        dx, dy = (x - half_px) * atlas_lib.ATLAS_UM, (y - half_px) * atlas_lib.ATLAS_UM
        gx, gy = int(x // atlas_lib.STRIDE), int(y // atlas_lib.STRIDE)
        if i0 <= gx < i1 and i0 <= gy < i1:
            rows.append({"region_x_um": centres[i, 0], "region_y_um": centres[i, 1], "x_um": centres[i, 0] + dx,
                         "y_um": centres[i, 1] + dy, "state": state, "p_state": round(p_state, 3),
                         "lineage": lineage if state == "intact" else "", "p_lineage": round(p_lineage, 3)})
    return pd.DataFrame(rows)
