"""The concept atlas: cell maps and image-quality maps of a smear at 0.46 um/px.

A fully convolutional network. Backbone: stem and first three stages of ConvNeXt-S (DINOv3 initialisation); stride
8 and 16 features are merged into a 128-channel map on a 3.68 um grid. Three groups of 1x1 output heads:
  CELL_CLASSES  15 cell maps trained on expert cell centres (peak = one cell)
  TEACHER_MAPS  15 maps trained on Cellpose-SAM objects and DinoBloom cell heads (used in training only)
  DENSE_MAPS     4 maps: glass, unresolved stain, object cover, focus
A region is measured by reading it with a 16 um ring, counting the peaks of every cell map inside the region and
averaging the dense maps (`measure_regions`). Training: smearlens/atlas_training.py and scripts/atlas/.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CELL_CLASSES = ["intact", "smudge", "damaged", "unfit", "artifact", "megakaryocyte", "platelet", "spicule",
                "any object", "blast", "promyelo/myelocyte", "meta/band/segmented", "erythroid", "lymphocyte/plasma",
                "monocyte"]
TEACHER_MAPS = ["nucleated", "red cell", "touching nucleated", "dark compact nucleus", "t intact", "t smudge",
                "t damaged", "t unfit", "t blast", "t promyelo/myelocyte", "t meta/band/segmented", "t erythroid",
                "t lymphocyte/plasma", "t monocyte", "t megakaryocyte"]
DENSE_MAPS = ["glass", "unresolved", "object cover", "focus"]
ATLAS_UM = 0.46          # input pixel size
STRIDE = 8               # output grid = 8 input pixels = 3.68 um
RING_UM = 16.0           # context read around each region
PEAK_THRESHOLD = 0.5
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Atlas(nn.Module):
    def __init__(self, backbone=None, channels=128):
        super().__init__()
        if backbone is None:                       # architecture only; weights come from a checkpoint
            import timm
            backbone = timm.create_model("convnext_small", pretrained=False, num_classes=0)
        self.stem = nn.Sequential(backbone.stem, backbone.stages[0])           # stride 4, 96 channels
        self.stages = nn.ModuleList([backbone.stages[1], backbone.stages[2]])  # stride 8 (192), stride 16 (384)
        self.lateral = nn.ModuleList([nn.Conv2d(192, 128, 1), nn.Conv2d(384, 128, 1)])
        self.neck = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.GELU(), nn.Conv2d(128, channels, 1), nn.GELU())
        self.cells = nn.Conv2d(channels, len(CELL_CLASSES), 1)
        self.teacher = nn.Conv2d(channels, len(TEACHER_MAPS), 1)
        self.dense = nn.Conv2d(channels, len(DENSE_MAPS), 1)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        """x: (B, 3, H, W) in [0, 1] at 0.46 um/px. Returns cell logits, teacher maps and dense maps (stride 8)."""
        f4 = self.stem((x - self.mean) / self.std)
        f8 = self.stages[0](f4)
        f16 = self.stages[1](f8)
        up = F.interpolate(self.lateral[1](f16), size=f8.shape[-2:], mode="bilinear", align_corners=False)
        z = self.neck(self.lateral[0](f8) + up)
        return self.cells(z), self.teacher(z), self.dense(z)


def load(path, device="cuda"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = Atlas(channels=int(ckpt["channels"]))
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval()


def crop_px(region_um):
    """Side in atlas pixels of a region plus its ring, rounded up to a multiple of 32."""
    p = int(round((region_um + 2 * RING_UM) / ATLAS_UM))
    return p + (-p) % 32


def counting_window(region_um):
    """Grid rows/columns [i0, i1) in which a region's cells are counted and its dense maps averaged.

    The window starts one ring width (16 um) from the crop edge. The crop is rounded up to a multiple of 32 pixels and
    centred on the region, so this window sits about 5.6 um (1.5 grid cells) up and left of the region's centre for
    a 193.2 um region. All published atlas measurements were made with this window; it is kept unchanged so that the
    released code reproduces them."""
    return int(round(RING_UM / ATLAS_UM / STRIDE)), int(round((RING_UM + region_um) / ATLAS_UM / STRIDE))


def cell_peaks(cell_logits):
    """Boolean map of detected cells: 3x3 local maxima with probability above 0.5, per class."""
    p = torch.sigmoid(cell_logits)
    return (p == F.max_pool2d(p, 3, 1, 1)) & (p > PEAK_THRESHOLD)


@torch.no_grad()
def measure_regions(net, crops, region_um, device="cuda", batch=32):
    """Region measurements from crops (n, P, P, 3) uint8 read with crop_px(region_um) at 0.46 um/px.

    Returns columns 'n <class>' (cells counted inside the region), 'n intact separated' (intact cells with no other
    detection within two grid cells) and 'd <map>' (mean of a dense map inside the region)."""
    i0, i1 = counting_window(region_um)
    cols = {f"n {c}": [] for c in CELL_CLASSES} | {"n intact separated": []} | {f"d {c}": [] for c in DENSE_MAPS}
    box = torch.ones(1, 1, 5, 5, device=device)
    for b in range(0, len(crops), batch):
        x = torch.from_numpy(np.ascontiguousarray(crops[b:b + batch])).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            cells, _, dense = net(x)
        peaks = cell_peaks(cells.float())
        any_cell = peaks.any(1, keepdim=True).float()
        separated = peaks[:, :1] & (F.conv2d(any_cell, box, padding=2) <= 1.0)
        inside = (slice(None), slice(None), slice(i0, i1), slice(i0, i1))
        counts = peaks[inside].float().sum((2, 3)).cpu().numpy()
        dense_mean = dense.float()[inside].mean((2, 3)).cpu().numpy()
        for i, c in enumerate(CELL_CLASSES):
            cols[f"n {c}"].append(counts[:, i])
        cols["n intact separated"].append(separated[inside].float().sum((2, 3)).cpu().numpy()[:, 0])
        for i, c in enumerate(DENSE_MAPS):
            cols[f"d {c}"].append(dense_mean[:, i])
    return {k: np.concatenate(v) for k, v in cols.items()}


@torch.no_grad()
def detect_cells(net, image, device="cuda"):
    """Cell detections in one image (H, W, 3) uint8 at 0.46 um/px: list of (x_px, y_px, class name)."""
    x = torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1)[None].float() / 255
    cells, _, _ = net(x)
    peaks = cell_peaks(cells.float())[0].cpu().numpy()
    out = []
    for k, c in enumerate(CELL_CLASSES):
        for gy, gx in zip(*np.nonzero(peaks[k])):
            out.append(((gx + 0.5) * STRIDE, (gy + 0.5) * STRIDE, c))
    return out


STATES = ("intact", "smudge", "damaged", "unfit")
LINEAGES = ("blast", "promyelo/myelocyte", "meta/band/segmented", "erythroid", "lymphocyte/plasma", "monocyte")


@torch.no_grad()
def nucleated_cells(net, images, device="cuda"):
    """Nucleated cells in images (n, H, W, 3) uint8 at 0.46 um/px, one row per cell.

    A cell is a 3x3 local maximum above 0.5 of the strongest of the four state maps (the detector checked against
    the expert cells in docs/atlas.md). Each cell gets its state and, from the lineage maps, its most likely lineage.
    Returns (image index, x_px, y_px, state, p_state, lineage, p_lineage) tuples; positions in image pixels."""
    state_idx = [CELL_CLASSES.index(c) for c in STATES]
    lineage_idx = [CELL_CLASSES.index(c) for c in LINEAGES]
    out = []
    for b in range(0, len(images), 16):
        x = torch.from_numpy(np.ascontiguousarray(images[b:b + 16])).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            cells, _, _ = net(x)
        p = torch.sigmoid(cells.float())
        best, state = p[:, state_idx].max(1)
        peaks = (best == F.max_pool2d(best[:, None], 3, 1, 1)[:, 0]) & (best > PEAK_THRESHOLD)
        p_lin, lineage = p[:, lineage_idx].max(1)
        for i, gy, gx in zip(*[v.cpu().numpy() for v in torch.nonzero(peaks, as_tuple=True)]):
            out.append((b + i, (gx + 0.5) * STRIDE, (gy + 0.5) * STRIDE, STATES[state[i, gy, gx]],
                        float(best[i, gy, gx]), LINEAGES[lineage[i, gy, gx]], float(p_lin[i, gy, gx])))
    return out
