#!/usr/bin/env python
"""Figures of the README: score map, multi-scale view with atlas detections, atlas maps, ranked regions.

The README figures use five public Cohort A slides (IDC PatientIDs, one DICOM series folder each):
  6C83 = 6C8349CC7260AE62E3B1396831A8398F   score map
  182B = 182BE0C5CDCD5072BB1864CDEE4D3D6E   multi-scale view
  642E = 642E92EFB79421734881B53E1E1B18B6   atlas maps, gallery
  E369 = E369853DF766FA44E1ED0FF613F563BD   atlas maps
  1679 = 1679091C5A880FAF6FB5E6087EB1B2DC   gallery

  python docs/figures/make_figures.py slides/6C83... --rois counting_fields_6C83.csv \
      --multiscale-slide slides/182B... --zoom 6329.56 23784.29 130 15 \
      --atlas-examples docs/figures/atlas_examples.csv --atlas-slides slides/642E... slides/E369... \
      --gallery slides/1679... slides/642E... --picks docs/figures/gallery_picks.csv

--rois: optional CSV of expert counting fields (x0_um, y0_um, x1_um, y1_um), drawn in green.
The window of the multi-scale view was chosen where the expert cell labels agree with the atlas marks.
The gallery and atlas regions were picked by eye; their positions are in the two CSV files next to this script.
This script only redraws the README figures; nothing else in the repository depends on it.
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, Rectangle

from smearlens import atlas as atlas_lib
from smearlens import slide as slide_lib
from smearlens.heads import REGION_UM, SmearLensHeads
from smearlens.pipeline import score_slide

matplotlib.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})


def score_map(img, img_um, table):
    """Within-slide rank of s' painted on the overview (NaN outside the candidates)."""
    m = np.full(img.shape[:2], np.nan)
    rank = table.smearlens.rank(pct=True).to_numpy()
    half = REGION_UM / 2 / img_um
    for (x, y), r in zip(table[["x_um", "y_um"]].to_numpy() / img_um, rank):
        m[int(y - half):int(y + half), int(x - half):int(x + half)] = r
    return m


def box(ax, x_um, y_um, size_um, scale, **kw):
    ax.add_patch(Rectangle(((x_um - size_um / 2) / scale, (y_um - size_um / 2) / scale), size_um / scale,
                           size_um / scale, fill=False, **kw))


def tissue_bbox(table, pad_um=1500):
    """Box around the smear (1st to 99th percentile of the region centres, so stray regions are ignored)."""
    x0, y0 = table[["x_um", "y_um"]].quantile(0.01) - pad_um
    x1, y1 = table[["x_um", "y_um"]].quantile(0.99) + pad_um
    return max(x0, 0), max(y0, 0), x1, y1


def figure_overview(img, img_um, table, rois, out):
    x0, y0, x1, y1 = (v / img_um for v in tissue_bbox(table))
    crop = (slice(int(y0), int(y1)), slice(int(x0), int(x1)))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 7.2 * (y1 - y0) / (x1 - x0) / 2 + 0.6))
    axs[0].imshow(img[crop])
    axs[0].set_title("Smear (overview)")
    im = axs[1].imshow(score_map(img, img_um, table)[crop], cmap="viridis", vmin=0, vmax=1)
    axs[1].set_title("SmearLens score (within-slide rank)")
    for ax in axs:
        ax.set_axis_off()
        for r in rois.itertuples():
            ax.add_patch(Rectangle(((r.x0_um / img_um) - x0, (r.y0_um / img_um) - y0), (r.x1_um - r.x0_um) / img_um,
                                   (r.y1_um - r.y0_um) / img_um, fill=False, ec="#00e000", lw=1.5))
        for r in table[table.selected].itertuples():
            box(ax, r.x_um - x0 * img_um, r.y_um - y0 * img_um, 4 * REGION_UM, img_um, ec="red", lw=1.5)
    fig.colorbar(im, ax=axs[1], fraction=0.04, pad=0.02)
    fig.savefig(out, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


MARKS = {"intact": ("+", "#00e676", "intact"),
         "smudge": ("o", "#ff1744", "smudged or damaged"),
         "damaged": ("o", "#ff1744", "smudged or damaged")}


def figure_zoom(slide, mpp, img, img_um, table, net, device, out, win_um=50.0, zoom=None):
    """Slide -> 2 mm field -> region -> small window with the cells found by the atlas.

    zoom: optional (x_um, y_um, wx_um, wy_um): region centre and window corner inside it. By default the best selected
    region and the window with the most intact cells that also holds a smudged or damaged cell."""
    if zoom is None:
        r = table[table.selected].sort_values("smearlens", ascending=False).iloc[0]
        x_um, y_um = r.x_um, r.y_um
    else:
        x_um, y_um = zoom[:2]
    field = slide_lib.read_square(slide, x_um, y_um, 2000, 500, mpp)
    region = slide_lib.read_square(slide, x_um, y_um, REGION_UM, int(round(REGION_UM / atlas_lib.ATLAS_UM)), mpp)
    big = slide_lib.read_square(slide, x_um, y_um, REGION_UM, 1600, mpp)       # sharper copy for display
    um = atlas_lib.ATLAS_UM
    cells = [(x * um, y * um, c) for x, y, c in atlas_lib.detect_cells(net, region, device)]
    # a cell often has peaks in several maps: keep one mark per cell, intact first, then smudged, then damaged
    kept = []
    for x, y, c in sorted(cells, key=lambda t: list(MARKS).index(t[2]) if t[2] in MARKS else 9):
        if c in MARKS and (c == "intact" or min([np.hypot(x - a, y - b) for a, b, _ in kept] or [99]) > 4):
            kept.append((x, y, c))
    cells = kept

    def inside(x, y, wx, wy, margin=0.0):
        return wx + margin <= x < wx + win_um - margin and wy + margin <= y < wy + win_um - margin

    if zoom is None:
        best, (wx, wy) = -1, (0.0, 0.0)
        for ty in np.arange(0, REGION_UM - win_um, win_um / 8):
            for tx in np.arange(0, REGION_UM - win_um, win_um / 8):
                found = [c for x, y, c in cells if inside(x, y, tx, ty, 4)]
                n = found.count("intact") if len(found) > found.count("intact") else -1
                if n > best:
                    best, (wx, wy) = n, (tx, ty)
    else:
        wx, wy = zoom[2:]
    s = big.shape[0] / REGION_UM
    win_px = int(win_um * s)
    window = big[int(wy * s):int(wy * s) + win_px, int(wx * s):int(wx * s) + win_px]

    fig, axs = plt.subplots(1, 4, figsize=(12, 3.6), gridspec_kw={"width_ratios": [0.55, 1, 1, 1], "wspace": 0.12})
    colours = ("#e53935", "#f2a900", "#1e88e5")          # box in panel i = frame of panel i + 1
    x0, y0, x1, y1 = (v / img_um for v in tissue_bbox(table))
    axs[0].imshow(img[int(y0):int(y1), int(x0):int(x1)])
    h = 1000 / img_um                                    # half of the 2 mm field, in overview pixels
    cx, cy = x_um / img_um - int(x0), y_um / img_um - int(y0)
    boxes = [(cx - h, cy - h, 2 * h)]
    side = REGION_UM * field.shape[0] / 2000
    axs[1].imshow(field)
    boxes.append((250 - side / 2, 250 - side / 2, side))
    axs[2].imshow(big)
    boxes.append((wx * s, wy * s, win_px))
    axs[3].imshow(window)
    shown = set()
    for x, y, c in cells:
        if inside(x, y, wx, wy, 3):
            marker, colour, name = MARKS[c]
            style = {"color": colour} if marker == "+" else {"facecolors": "none", "edgecolors": colour}
            axs[3].scatter((x - wx) * s, (y - wy) * s, marker=marker, s=90 if marker == "+" else 260, linewidths=2,
                           label=None if name in shown else name, **style)
            shown.add(name)
    axs[3].legend(loc="lower center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=8, frameon=False)
    sw, sh = (x1 - x0) * img_um / 1e4, (y1 - y0) * img_um / 1e4
    titles = [("Whole smear", f"{sw:.1f} × {sh:.1f} cm"), ("Field", "2 × 2 mm"),
              ("Region", f"{REGION_UM:.0f} × {REGION_UM:.0f} µm"),
              ("Cells found by the atlas", f"{win_um:.0f} × {win_um:.0f} µm")]
    for k, ax in enumerate(axs):
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(k > 0)
            sp.set_color(colours[k - 1] if k else "none")
            sp.set_linewidth(2.2)
        ax.set_title(titles[k][0], fontsize=9.5, pad=14)
        ax.text(0.5, 1.012, titles[k][1], transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color="#666666")
    for k, (bx, by, bs) in enumerate(boxes):
        axs[k].add_patch(Rectangle((bx, by), bs, bs, fill=False, ec=colours[k], lw=1.6))
        for (px, py), (qx, qy) in (((bx + bs, by), (0, 1)), ((bx + bs, by + bs), (0, 0))):
            fig.add_artist(ConnectionPatch((px, py), (qx, qy), "data", "axes fraction", axesA=axs[k], axesB=axs[k + 1],
                                           color=colours[k], lw=0.9, alpha=0.8))
    fig.savefig(out, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


def figure_atlas(slides, examples, net, device, out):
    """Atlas outputs on a few regions (one row each): the region, cell maps from the expert-labelled head and the
    teacher head, and two dense maps. slides: list of (slide, mpp); examples: CSV rows (slide index from 1)."""
    import torch
    cols = [("intact\n(expert-labelled head)", "cells", "intact"),
            ("smudged or damaged\n(expert-labelled head)", "cells", ("smudge", "damaged")),
            ("smudged or damaged\n(teacher head)", "teacher", ("t smudge", "t damaged")),
            ("glass\n(bright: empty)", "dense", "glass"), ("focus\n(bright: sharp)", "dense", "focus")]
    fig, axs = plt.subplots(len(examples), 1 + len(cols), figsize=(2.0 * (1 + len(cols)), 2.45 * len(examples)))
    axs = np.atleast_2d(axs)
    n = atlas_lib.crop_px(REGION_UM)
    for row, e in enumerate(examples.itertuples()):
        slide, mpp = slides[int(e.slide) - 1]
        crop = slide_lib.read_square(slide, e.x_um, e.y_um, n * atlas_lib.ATLAS_UM, n, mpp)
        with torch.no_grad():
            x = torch.from_numpy(crop).to(device).permute(2, 0, 1)[None].float() / 255
            cells, teacher, dense = net(x)
        maps = {"cells": torch.sigmoid(cells[0]).cpu().numpy(), "teacher": teacher[0].clamp(0, 1).cpu().numpy(),
                "dense": dense[0].clamp(0, 1).cpu().numpy()}
        ring = int(round(atlas_lib.RING_UM / atlas_lib.ATLAS_UM))                 # show the region without its ring
        axs[row, 0].imshow(crop[ring:n - ring, ring:n - ring])
        axs[row, 0].set_ylabel(e.label, fontsize=9)
        g0 = int(round(atlas_lib.RING_UM / atlas_lib.ATLAS_UM / atlas_lib.STRIDE))
        g1 = g0 + int(round(REGION_UM / atlas_lib.ATLAS_UM / atlas_lib.STRIDE))
        for col, (title, kind, names) in enumerate(cols, 1):
            names = (names,) if isinstance(names, str) else names
            classes = {"cells": atlas_lib.CELL_CLASSES, "teacher": atlas_lib.TEACHER_MAPS,
                       "dense": atlas_lib.DENSE_MAPS}[kind]
            m = np.max([maps[kind][classes.index(c)] for c in names], 0)[g0:g1, g0:g1]
            axs[row, col].imshow(m, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            if row == 0:
                axs[row, col].set_title(title, fontsize=8)
        if row == 0:
            axs[row, 0].set_title(f"region\n({REGION_UM:.0f} µm)", fontsize=8)
    for ax in axs.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout(h_pad=1.0, w_pad=0.3)
    fig.savefig(out, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


TIERS = (("best 1 %", 0.99, 1.0), ("top 10-25 %", 0.75, 0.90), ("middle", 0.40, 0.60), ("bottom 10 %", 0.0, 0.10))


def band_picks(table, lo, hi, n):
    """n regions spread evenly over one band of the within-slide ranking, best first."""
    pct = table.smearlens.rank(pct=True)
    band = table[(pct > lo) & (pct <= hi)].sort_values("smearlens", ascending=False)
    return band.iloc[np.linspace(0, len(band) - 1, n).round().astype(int)]


def figure_gallery(slides, out, n=4, picks=None):
    """For each slide (slide, mpp, table): n regions per ranking band (TIERS), ordered best to worst.

    picks: optional table (slide, band, x_um, y_um) of the regions to show, slide numbered from 1. Without it the
    regions are spread evenly over each band."""
    ratios = sum(([1] * n + [0.25] for _ in slides), [])[:-1]          # a narrow empty column between slides
    fig, axs = plt.subplots(len(TIERS), len(ratios), figsize=(1.75 * sum(ratios), 1.85 * len(TIERS)),
                            gridspec_kw={"width_ratios": ratios})
    bar = 50 / REGION_UM * 300                                          # 50 um scale bar
    for k, (slide, mpp, table) in enumerate(slides):
        cols = range(k * (n + 1), k * (n + 1) + n)
        axs[0, cols[0]].set_title(f"Slide {k + 1}", loc="left", fontsize=10)
        for row, (name, lo, hi) in enumerate(TIERS):
            if picks is None:
                shown = band_picks(table, lo, hi, n)
            else:
                chosen = picks[(picks.slide == k + 1) & (picks.band == name)]
                key = lambda t: t.x_um.round(1).astype(str) + "," + t.y_um.round(1).astype(str)
                shown = table[key(table).isin(key(chosen))]
                shown = shown.sort_values("smearlens", ascending=False)
            for r, c in zip(shown.itertuples(), cols):
                axs[row, c].imshow(slide_lib.read_square(slide, r.x_um, r.y_um, REGION_UM, 300, mpp))
                axs[row, c].set_xticks([]), axs[row, c].set_yticks([])
            axs[row, cols[0]].plot([12, 12 + bar], [285, 285], color="white", lw=4, solid_capstyle="butt")
            axs[row, cols[0]].plot([12, 12 + bar], [285, 285], color="black", lw=2, solid_capstyle="butt")
            if k == 0:
                axs[row, 0].set_ylabel(name, fontsize=9)
    for c in range(n, len(ratios), n + 1):
        for ax in axs[:, c]:
            ax.set_axis_off()
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    fig.savefig(out, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


def scored(path, a):
    """Region table of one slide, cached in the output folder."""
    cache = a.out / f"{Path(path).name}_regions.csv"
    if cache.exists():
        return pd.read_csv(cache)
    table = score_slide(path, SmearLensHeads.load(a.heads), a.atlas, device=a.device)
    table.to_csv(cache, index=False)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slide", help="slide for the score map")
    ap.add_argument("--multiscale-slide", default=None, help="slide for the multi-scale figure (default: SLIDE)")
    ap.add_argument("--zoom", nargs=4, type=float, default=None, metavar=("X_UM", "Y_UM", "WX_UM", "WY_UM"),
                    help="region centre and window corner for the multi-scale figure")
    ap.add_argument("--atlas-examples", default=None, help="CSV of the atlas figure regions (slide, x_um, y_um, label)")
    ap.add_argument("--atlas-slides", nargs="+", default=None, help="slides the atlas CSV refers to (slide 1, 2, ...)")
    ap.add_argument("--gallery", nargs="+", default=None, help="slides for the region gallery (default: SLIDE)")
    ap.add_argument("--picks", default=None, help="CSV of the gallery regions (see docs/figures/gallery_picks.csv)")
    ap.add_argument("--rois", default=None)
    ap.add_argument("--heads", default="weights/smearlens_heads.npz")
    ap.add_argument("--atlas", default="weights/smearlens_atlas.pt")
    ap.add_argument("--out", default="docs/images", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    net = atlas_lib.load(a.atlas, a.device)

    slide = slide_lib.open_slide(a.slide)
    mpp = slide_lib.pixel_size(slide)
    rois = pd.read_csv(a.rois) if a.rois else pd.DataFrame(columns=["x0_um", "y0_um", "x1_um", "y1_um"])
    figure_overview(slide_lib.overview(slide, mpp, 8.0), 8.0, scored(a.slide, a), rois, a.out / "overview.jpg")

    path = a.multiscale_slide or a.slide
    slide = slide_lib.open_slide(path)
    mpp = slide_lib.pixel_size(slide)
    figure_zoom(slide, mpp, slide_lib.overview(slide, mpp, 8.0), 8.0, scored(path, a), net, a.device,
                a.out / "multiscale.jpg", zoom=a.zoom)
    if a.atlas_examples:
        slides = [(s, slide_lib.pixel_size(s)) for s in map(slide_lib.open_slide, a.atlas_slides or [path])]
        figure_atlas(slides, pd.read_csv(a.atlas_examples), net, a.device, a.out / "atlas.jpg")

    gallery = []
    for path in a.gallery or [a.slide]:
        s = slide_lib.open_slide(path)
        gallery.append((s, slide_lib.pixel_size(s), scored(path, a)))
    figure_gallery(gallery, a.out / "gallery.jpg", picks=pd.read_csv(a.picks) if a.picks else None)


if __name__ == "__main__":
    main()
