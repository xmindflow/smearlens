#!/usr/bin/env python
"""Downstream evaluation: do the selected fields give the expert myelogram?

On every slide with an expert myelogram of at least 50 cells, each selector picks tissue tiles (38.6 µm) outside the
expert regions until their union covers 2% or 5% of the union area of all candidate tiles. A tile inherits the score
of the candidate region that contains it. SmearLens is refined: it takes twice the budget, drops the more damaged half
(atlas damaged share; tiles without a measurement count as damaged) and refills to the budget. The comparators use
their ranking alone; with --matched they are refined in the same way.

From the selected tiles, area-weighted probe probabilities give
  TV-L   total variation distance to the expert myelogram, local probe (10 groups),
  TV-I   the same with the independent probe (9 groups, no megakaryocytes),
  Blast  absolute error of the blast share, independent probe,
  Dmg.   damaged share estimated by the local probe.
Paired differences: per-slide means over the seeds, Wilcoxon test and 2,000 slide bootstraps.
Slides with fewer than ten tissue tiles in expert counting fields are left out of the expert-field rows only; the column
"slides" gives the number of slides behind every row.

Inputs, in the cohort folder (for Cohort A: scripts/download.py --downstream; docs/downstream.md gives the format):
  downstream_tiles.parquet    tiles: position, tissue, expert regions, the candidate region that contains the tile,
                              atlas damaged share, local and independent probe outputs
  downstream_scores.parquet   region scores, one column "<selector>|<seed>" per selector and seed; SmearLens is "SL"
  expert_myelogram.csv        expert shares per group and the number of myelogram cells per slide
--scores results/scores.npz replaces the SmearLens columns by the scores of scripts/evaluate.py.

Many tiles share a score (all tiles of one region), and the order of such ties decides which of them fill the budget.
np.argsort breaks ties differently in different numpy versions, so the Cohort A tile table stores the tile order of
our run for each selector ("order <selector>|<seed>"), and the script uses it when present. Otherwise, and with
--scores, ties are broken in row order (stable sort).

Usage: python scripts/evaluate_downstream.py --cohort data/A [--matched] [--scores results/scores.npz]
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TILE_UM = 38.6


class UnionArea:
    """Tile footprints on a 3.86 µm raster (a tile = 10 x 10 cells), to take tiles until their union reaches a share
    of the union area of all candidates, and to weight each tile by its share of the selected area: every raster cell
    of the union is split equally among the selected tiles that cover it."""

    def __init__(self, x, y, cand):
        cell, self.hw = TILE_UM / 10, 5
        self.cx = np.round((x - x.min()) / cell).astype(int) + self.hw + 1
        self.cy = np.round((y - y.min()) / cell).astype(int) + self.hw + 1
        self.grid = np.zeros((self.cy.max() + self.hw + 2, self.cx.max() + self.hw + 2), np.int32)
        self.paint(cand, 1)
        self.total = int((self.grid > 0).sum())
        self.paint(cand, -1)

    def win(self, i):
        return self.grid[self.cy[i] - self.hw:self.cy[i] + self.hw, self.cx[i] - self.hw:self.cx[i] + self.hw]

    def paint(self, tiles, v):
        for i in tiles:
            self.win(i)[...] += v

    def take(self, order, share, at_least=10):
        target, got, out = share * self.total, 0, []
        for i in order:
            w = self.win(i)
            got += int((w == 0).sum())
            w += 1
            out.append(i)
            if got >= target and len(out) >= at_least:
                break
        out = np.array(out, int)
        self.paint(out, -1)
        return out

    def weights(self, tiles):
        self.paint(tiles, 1)
        w = np.array([(1.0 / self.win(i)).mean() for i in tiles])
        self.paint(tiles, -1)
        return w / w.sum()


def refined(area, order, damaged, share):
    """Twice the budget, the more damaged half removed, refilled to the budget."""
    top = area.take(order, 2 * share, 20)
    d = np.where(np.isfinite(damaged[top]), damaged[top], 1.0)
    return area.take(top[d <= np.median(d)], share)


def select_slide(t, scores, matched):
    """Area-weighted probe outputs of every selection on one slide."""
    x, y = t.x_um.to_numpy(float), t.y_um.to_numpy(float)
    tissue = t.tissue.to_numpy(bool)
    cand = np.where(tissue & ~t.in_expert_region.to_numpy(bool))[0]
    local = t[[c for c in t.columns if c.startswith("local ")]].to_numpy(float)
    indep = t[[c for c in t.columns if c.startswith("independent ")]].to_numpy(float)
    damaged = t.atlas_damaged_share.to_numpy(float)
    area = UnionArea(x, y, cand)
    region = t.region_row.to_numpy()

    def summary(tiles):
        w = area.weights(tiles)
        return w @ local[tiles], w @ indep[tiles]

    out = {}
    fields = np.where(t.in_counting_field.to_numpy(bool) & tissue)[0]
    if len(fields) >= 10:
        out["Expert fields"] = summary(fields)
    random = np.random.default_rng(zlib.crc32(t.slide.iloc[0].encode())).random(len(t))
    columns = {"random": random} | {c: np.where(region >= 0, scores[c][np.maximum(region, 0)], -1e9) for c in scores}
    for name, v in columns.items():
        if f"order {name}" in t.columns:   # the tile order of our run (ties as numpy 2 broke them there)
            rank = t[f"order {name}"].to_numpy()
            order = cand[np.argsort(rank[cand])]
        else:                              # recomputed scores: ties in row order, the same on every machine
            order = cand[np.argsort(-v[cand], kind="stable")]
        for share in (0.02, 0.05):
            plain = area.take(order, share)
            out[(name, share, "plain")] = summary(plain)
            if name.split("|")[0] == "SL" or (matched and name != "random"):
                out[(name, share, "refined")] = summary(refined(area, order, damaged, share))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", default="data/A", type=Path)
    ap.add_argument("--scores", default=None, type=Path, help="scores.npz of scripts/evaluate.py for the SmearLens rows")
    ap.add_argument("--matched", action="store_true", help="refine the comparators in the same way as SmearLens")
    ap.add_argument("--out", default=None, type=Path,
                    help="default results/downstream.csv, or results/downstream_matched.csv with --matched")
    a = ap.parse_args()
    a.out = a.out or Path("results") / ("downstream_matched.csv" if a.matched else "downstream.csv")

    tiles = pd.read_parquet(a.cohort / "downstream_tiles.parquet")
    S = pd.read_parquet(a.cohort / "downstream_scores.parquet")
    expert = pd.read_csv(a.cohort / "expert_myelogram.csv").set_index("slide")
    selectors = list(dict.fromkeys(c.split("|")[0] for c in S.columns if "|" in c))
    seeds = sorted({c.split("|")[1] for c in S.columns if c.startswith("SL|")})
    if "SL" not in selectors:
        raise SystemExit("downstream_scores.parquet needs the SmearLens columns SL|<seed>")
    names = {m: "SmearLens" if m == "SL" else m for m in selectors}
    if a.scores is not None:  # rows of downstream_scores.parquet are rows of regions.parquet
        z, c = np.load(a.scores), a.cohort.name
        seeds = sorted(k.split("|")[1] for k in z.files if k.startswith(f"{c}>{c}|"))
        if not seeds:
            raise SystemExit(f"{a.scores} has no in-domain scores of cohort {c} (keys '{c}>{c}|<seed>')")
        S = S.drop(columns=[k for k in S.columns if k.startswith("SL|")])
        for s in seeds:
            S[f"SL|{s}"] = z[f"{c}>{c}|{s}"][S.region_row.to_numpy()]
        tiles = tiles.drop(columns=[k for k in tiles.columns if k.startswith("order SL|")])
    full = {c: np.full(int(S.region_row.max()) + 1, np.nan) for c in S.columns if "|" in c}
    for c in full:
        full[c][S.region_row.to_numpy()] = S[c].to_numpy(float)

    groups = [c[len("local "):] for c in tiles.columns if c.startswith("local ")]
    myelo = [i for i, g in enumerate(groups) if not g.startswith("_")]
    myelo_ind = [i for i in myelo if groups[i] != "megakaryocyte"]
    blast, dmg = groups.index("blast"), groups.index("_damaged")
    # The slide order fixes the bootstrap draws. Our run went through the sorted slides of regions.parquet in six
    # interleaved shards; without that table, the slides are sorted.
    candidates = tiles.tissue.astype(bool) & ~tiles.in_expert_region.astype(bool)
    usable = set(tiles.slide[candidates]) & set(expert.index[expert.n_myelo >= 50])
    if not usable:
        raise SystemExit("no slide has both candidate tiles and an expert myelogram of at least 50 cells")
    regions = a.cohort / "regions.parquet"
    ranking = sorted(pd.read_parquet(regions, columns=["slide"]).slide.unique()) if regions.exists() else sorted(usable)
    slides = [p for k in range(6) for p in ranking[k::6] if p in usable]

    R = {}
    for i, (slide, t) in enumerate(tiles[tiles.slide.isin(slides)].groupby("slide", sort=True)):
        R[slide] = select_slide(t.reset_index(drop=True), full, a.matched)
        print(f"{i + 1}/{len(slides)} {slide}", end="\r", flush=True)

    def tv(p, slide, idx):
        q = p[idx] / p[idx].sum()
        e = expert.loc[slide, [groups[i] for i in idx]].to_numpy(float)
        return 0.5 * np.abs(q - e / e.sum()).sum()

    def blast_share(p, idx):
        return p[blast] / p[idx].sum()

    def per_slide(keys, on):
        """Per-slide TV-L, TV-I, blast error, damage; TV and damage averaged over seeds, the blast error of the seed mean
        of the blast share."""
        out = []
        for s in on:
            loc, ind = zip(*[R[s][k] for k in keys])
            e = expert.loc[s, [groups[i] for i in myelo_ind]].to_numpy(float)
            out.append([np.mean([tv(p, s, myelo) for p in loc]), np.mean([tv(p, s, myelo_ind) for p in ind]),
                        abs(np.mean([blast_share(p, myelo_ind) for p in ind]) - e[[groups[i] for i in myelo_ind].index("blast")] / e.sum()),
                        np.mean([p[dmg] for p in loc])])
        return np.array(out)

    rows, M = [], {}
    with_fields = [s for s in slides if "Expert fields" in R[s]]
    if len(with_fields) < len(slides):
        print(f"expert fields: {len(with_fields)} of {len(slides)} slides have at least ten tissue tiles in them")

    def bootstrap(n):
        rng = np.random.default_rng(0)
        return [rng.integers(0, n, n) for _ in range(2000)]

    boot = {n: bootstrap(n) for n in {len(slides), len(with_fields)} if n}
    for share in (0.02, 0.05):
        budget = int(share * 100)
        if with_fields:
            M[("Expert fields", budget)] = per_slide(["Expert fields"], with_fields)
        M[("Random", budget)] = per_slide([("random", share, "plain")], slides)
        for m in selectors:
            kind = "refined" if m == "SL" or a.matched else "plain"
            m_seeds = [c.split("|")[1] for c in S.columns if c.startswith(f"{m}|")]
            M[(names[m], budget)] = per_slide([(f"{m}|{s}", share, kind) for s in m_seeds], slides)
        M[("SmearLens, ranking only", budget)] = per_slide([(f"SL|{s}", share, "plain") for s in seeds], slides)
        for name in ["Expert fields", "Random"] + [names[m] for m in selectors] + ["SmearLens, ranking only"]:
            if (name, budget) not in M:
                continue
            v = M[(name, budget)].mean(0)
            rows.append({"budget %": budget, "selector": name, "TV-L": v[0], "TV-I": v[1], "Blast": v[2], "Dmg.": v[3],
                         "slides": len(M[(name, budget)])})
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))

    print("\nSmearLens minus comparator, per-slide paired (mean, 95% bootstrap interval, Wilcoxon p):")
    paired = []
    for budget in (2, 5):
        for c in [names[m] for m in selectors if m != "SL"] + ["Expert fields", "Random"]:
            if (c, budget) not in M:
                continue
            on = [s in with_fields for s in slides] if c == "Expert fields" else slice(None)
            d = M[("SmearLens", budget)][on] - M[(c, budget)]
            parts = []
            for j, k in enumerate(("TV-L", "TV-I", "Blast", "Dmg.")):
                bs = [d[b, j].mean() for b in boot[len(d)]]
                lo, hi, p = np.percentile(bs, 2.5), np.percentile(bs, 97.5), wilcoxon(d[:, j]).pvalue
                paired.append({"budget %": budget, "comparator": c, "metric": k, "difference": d[:, j].mean(),
                               "low": lo, "high": hi, "wilcoxon p": p, "slides": len(d)})
                parts.append(f"{k} {d[:, j].mean():+.3f} [{lo:+.3f}, {hi:+.3f}] p {p:.3f}")
            print(f"  {budget}% vs {c:13s} " + "  ".join(parts))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    pd.DataFrame(paired).to_csv(a.out.with_name(a.out.stem + "_paired.csv"), index=False)


if __name__ == "__main__":
    main()
