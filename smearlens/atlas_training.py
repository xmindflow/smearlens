"""Everything the atlas needs for training: label groups, IDC annotations, training targets and the loss.

The training data are prepared by the scripts in scripts/atlas/ (see docs/atlas.md). Their files:
  tiles/<slide>.npz      JPEG tiles at 0.23 um/px: random whole-tissue tiles and expert rectangles with their cells
  targets/<slide>.npz    per tile: teacher points (centre and weights), dense maps, and for expert rectangles the
                         rectangle and the expert cells
TrainingTiles turns these into network inputs at 0.46 um/px and targets on the 3.68 um output grid.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .atlas import CELL_CLASSES, STRIDE

TILE_UM = 0.23          # pixel size of the training tiles
TILE_PX = 768           # side of a random tile (177 um)
GRID_PX = 16            # tile pixels per output grid cell (3.68 um)

# ------------------------------------------------------------------------------------------- label groups
# Consensus labels of the IDC collection, grouped into the cell maps of the atlas.
STATE = {"smudge_cell": "smudge", "damaged_cell": "damaged", "technically_unfit": "unfit"}
LINEAGE = {
    "blast": ["lymphocytic_blast", "myelocytic_blast", "monocytic_blast", "unknown_blast", "lymphoid_precursor_cell"],
    "promyelo/myelocyte": ["promyelocyte", "neutrophilic_myelocyte", "eosinophilic_myelocyte", "basophilic_myelocyte",
                           "degranulated_neutrophilic_myelocyte", "myeloid_precursor_cell"],
    "meta/band/segmented": ["neutrophilic_metamyelocyte", "neutrophilic_band", "segmented_neutrophil",
                            "eosinophilic_metamyelocyte", "eosinophilic_band", "segmented_eosinophil",
                            "basophilic_metamyelocyte", "basophilic_band", "segmented_basophil",
                            "degranulated_neutrophilic_metamyelocyte"],
    "erythroid": ["proerythroblast", "basophilic_erythroblast", "polychromatic_erythroblast",
                  "orthochromatic_erythroblast"],
    "lymphocyte/plasma": ["lymphocyte", "lymphoidocyte", "prolymphocyte", "plasma_cell"],
    "monocyte": ["monocyte", "promonocyte"],
    "megakaryocyte": ["megakaryocyte", "micromegakaryocyte", "promegakaryocyte"],
}
# labels that set a non-intact cell map (everything else that is a cell counts as intact)
QUALITY = {"smudge_cell": "smudge", "damaged_cell": "damaged", "technically_unfit": "unfit", "artifact": "artifact",
           "megakaryocyte": "megakaryocyte", "micromegakaryocyte": "megakaryocyte",
           "promegakaryocyte": "megakaryocyte", "thrombocyte": "platelet", "giant_platelet": "platelet",
           "thrombocyte_aggregate": "platelet", "spicule": "spicule"}
IGNORED = {"erythrocyte", "no_consensus_found", "phagocytosis", "neutrophil_extracellular_trap"}
NOT_A_CELL = {"thrombocyte", "giant_platelet", "thrombocyte_aggregate", "spicule", "artifact", "erythrocyte"}
LINEAGE_OF = {label: group for group, labels in LINEAGE.items() for label in labels}


def cell_maps_of(label):
    """Indices of the cell maps that an expert label switches on ([] for ignored labels)."""
    if label in IGNORED:
        return []
    maps = [CELL_CLASSES.index(QUALITY.get(label, "intact"))]
    if label not in NOT_A_CELL:
        maps.append(CELL_CLASSES.index("any object"))
    group = LINEAGE_OF.get(label)
    if group is not None and group != "megakaryocyte":
        maps.append(CELL_CLASSES.index(group))
    return maps


def cell_state(label):
    """intact / smudge / damaged / unfit for a nucleated cell, None for anything else."""
    if label in STATE:
        return STATE[label]
    return "intact" if label not in NOT_A_CELL and label not in IGNORED else None


# -------------------------------------------------------------------------------------------- IDC slides
def idc_series(folder):
    """The DICOM files under folder (searched recursively), grouped as {SeriesDescription: [files]} for the
    annotation series and {"slide": [files]} for the image series."""
    import pydicom
    out = {}
    for f in glob.glob(os.path.join(folder, "**", "*.dcm"), recursive=True):
        h = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["Modality", "SeriesDescription"])
        key = str(h.get("SeriesDescription", "")) if h.get("Modality") == "ANN" else "slide"
        out.setdefault(key, []).append(f)
    return out


def idc_shapes(series, prefix):
    """Bounding boxes (label, x0, y0, x1, y1) in full-resolution pixels of the annotation series whose description
    starts with prefix: 'Monolayer' for the expert rectangles, 'Consensus' for the consensus cells."""
    import highdicom as hd
    import pydicom
    files = next((f for d, f in sorted(series.items()) if d.startswith(prefix)), [])
    out = []
    for f in files:
        ann = hd.ann.MicroscopyBulkSimpleAnnotations.from_dataset(pydicom.dcmread(f))
        for group in ann.get_annotation_groups():
            for c in group.get_graphic_data(coordinate_type=ann.AnnotationCoordinateType):
                c = np.asarray(c, float)[:, :2]
                out.append((group.label, c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()))
    return out


def decode(jpeg):
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]


# ---------------------------------------------------------------------------------------- teacher weights
def teacher_weights(v):
    """Teacher map weights of every object from its row in the targets file.

    v columns: nucleated probability, area (um^2), contact share, dark share, 4 cell-state and 7 lineage
    probabilities of DinoBloom-B (zero for objects that were not embedded)."""
    p_nuc, area, touch, dark = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    state, lineage = v[:, 4:8], v[:, 8:15]
    red = (1 - p_nuc) * ((area > 12) & (area < 90))
    embedded = state.sum(1) > 0
    return np.concatenate([p_nuc[:, None], red[:, None], (p_nuc * (touch > 0.25))[:, None],
                           (p_nuc * (dark > 0.85) * (area < 50))[:, None],
                           p_nuc[:, None] * state * embedded[:, None],
                           (p_nuc * state[:, 0])[:, None] * lineage], 1).astype(np.float32)


def gaussian_maps(size, points, weights, sigma, mode):
    """Maps (K, size, size) with a Gaussian of width sigma at every point (grid units).

    mode 'sum' adds the Gaussians, scaled by the weights (teacher maps); mode 'max' keeps the highest Gaussian and
    sets the cell under each point to 1 (expert cells, for the focal loss)."""
    out = np.zeros((weights.shape[1], size, size), np.float32)
    r = int(3 * sigma) + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    for (px, py), w in zip(points, weights):
        ix, iy = int(px), int(py)
        if not (0 <= ix < size and 0 <= iy < size):
            continue
        g = np.exp(-((xx + ix + 0.5 - px) ** 2 + (yy + iy + 0.5 - py) ** 2) / (2 * sigma ** 2))
        y0, y1, x0, x1 = max(0, iy - r), min(size, iy + r + 1), max(0, ix - r), min(size, ix + r + 1)
        g = g[y0 - iy + r:y1 - iy + r, x0 - ix + r:x1 - ix + r]
        for k in np.nonzero(w)[0]:
            if mode == "sum":
                out[k, y0:y1, x0:x1] += w[k] * g
            else:
                out[k, y0:y1, x0:x1] = np.maximum(out[k, y0:y1, x0:x1], g)
                out[k, iy, ix] = 1.0
    return out


# --------------------------------------------------------------------------------------- training samples
def make_sample(tile, atlas_um, crop_px, rng=None, full=False):
    """Network input and targets for one tile.

    tile: dict with 'im' (H, W, 3) at 0.23 um/px, teacher points 'xy' and rows 'v', dense maps 'bg' on the 16 px
    grid and, for expert rectangles, 'rect', 'elab' and 'ebox'. A random crop_px square at atlas_um is cut (around
    the expert rectangle in 85 % of cases) and flipped; full=True keeps the whole tile without augmentation.
    Returns tensors: image (3, P, P) in [0, 1], cell targets, cell mask (1 inside the expert rectangle), teacher
    targets and dense targets, all on the output grid."""
    im = tile["im"]
    scale = atlas_um / TILE_UM
    c = int(round(crop_px * scale))
    h, w = im.shape[:2]
    if not full and (h < c or w < c):                       # small rectangles: pad with glass
        ph, pw = max(0, c - h), max(0, c - w)
        im = np.pad(im, ((0, ph), (0, pw), (0, 0)), constant_values=255)
        bg = tile["bg"]
        padded = np.zeros((bg.shape[0], int(np.ceil(im.shape[0] / GRID_PX)), int(np.ceil(im.shape[1] / GRID_PX))),
                          np.float32)
        padded[0] = 1
        padded[:, :bg.shape[1], :bg.shape[2]] = bg
        tile = dict(tile, im=im, bg=padded)
        h, w = im.shape[:2]
    if full:
        x0, y0 = 0, 0
        cw, ch = w, h
    else:
        c = min(c, h, w)
        if "rect" in tile and rng.random() < 0.85:
            r = tile["rect"]
            cx, cy = rng.uniform(r[0], r[2]), rng.uniform(r[1], r[3])
            x0, y0 = int(np.clip(cx - c / 2, 0, w - c)), int(np.clip(cy - c / 2, 0, h - c))
        else:
            x0, y0 = int(rng.integers(0, w - c + 1)), int(rng.integers(0, h - c + 1))
        cw, ch = c, c
    pw, ph = int(round(cw / scale)) // 32 * 32, int(round(ch / scale)) // 32 * 32
    sx, sy = cw / pw, ch / ph
    x = cv2.resize(np.ascontiguousarray(im[y0:y0 + int(ph * sy), x0:x0 + int(pw * sx)]), (pw, ph),
                   interpolation=cv2.INTER_AREA)
    gh, gw = ph // STRIDE, pw // STRIDE
    size = max(gh, gw)

    def grid(xy):                                            # tile pixels -> output grid units
        return np.stack([(xy[:, 0] - x0) / (sx * STRIDE), (xy[:, 1] - y0) / (sy * STRIDE)], 1)

    teacher = gaussian_maps(size, grid(tile["xy"]), teacher_weights(tile["v"]), 1.0, "sum")[:, :gh, :gw]
    bg = tile["bg"]
    gx0, gy0, bw, bh = x0 / GRID_PX, y0 / GRID_PX, cw / GRID_PX, ch / GRID_PX
    bg = bg[:, int(gy0):int(np.ceil(gy0 + bh)), int(gx0):int(np.ceil(gx0 + bw))]
    dense = np.stack([cv2.resize(b, (gw, gh), interpolation=cv2.INTER_AREA if gw < b.shape[1] else cv2.INTER_LINEAR)
                      for b in bg])
    dense[3] = np.log1p(dense[3]) / 8                         # focus energy on a log scale
    cells = np.zeros((len(CELL_CLASSES), gh, gw), np.float32)
    mask = np.zeros((1, gh, gw), np.float32)
    if "rect" in tile:
        r = grid(np.array([[tile["rect"][0], tile["rect"][1]], [tile["rect"][2], tile["rect"][3]]], np.float32))
        top, bottom = max(0, int(np.ceil(r[0, 1]))), max(0, int(r[1, 1]))
        left, right = max(0, int(np.ceil(r[0, 0]))), max(0, int(r[1, 0]))
        mask[0, top:bottom, left:right] = 1
        points, weights = [], []
        for label, box in zip(tile["elab"], tile["ebox"]):
            maps = cell_maps_of(label)
            if maps:
                wv = np.zeros(len(CELL_CLASSES), np.float32)
                wv[maps] = 1
                points.append([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                weights.append(wv)
        if points:
            cells = gaussian_maps(size, grid(np.array(points, np.float32)), np.array(weights), 1.0, "max")[:, :gh, :gw]
    if not full and rng.random() < 0.5:                       # horizontal flip
        x = x[:, ::-1]
        cells, mask, teacher, dense = (a[..., ::-1] for a in (cells, mask, teacher, dense))
    if not full and rng.random() < 0.5:                       # vertical flip
        x = x[::-1]
        cells, mask, teacher, dense = (a[:, ::-1] for a in (cells, mask, teacher, dense))

    def t(a):
        return torch.from_numpy(np.ascontiguousarray(a))
    return t(x).permute(2, 0, 1).float() / 255, t(cells), t(mask), t(teacher), t(dense)


class TrainingTiles(torch.utils.data.Dataset):
    """Tiles of the training (or held-out) slides; every sample is a random crop of a random tile.

    Half of the samples come from expert rectangles, half from random whole-tissue tiles."""

    def __init__(self, tile_dir, target_dir, held_out, atlas_um=0.46, crop_px=384, held_out_set=False, n=1, seed=0):
        self.tile_dir, self.atlas_um, self.crop_px, self.n, self.seed = Path(tile_dir), atlas_um, crop_px, n, seed
        self.items = []
        for f in sorted(glob.glob(os.path.join(target_dir, "*.npz"))):
            if (Path(f).stem in held_out) != held_out_set:
                continue
            with np.load(f, allow_pickle=True) as z:
                keys = sorted({k.rsplit("_", 1)[0] for k in z.files if k.endswith("_xy")})
            self.items += [(f, k) for k in keys]
        self.rectangles = [it for it in self.items if it[1].startswith("roi")]
        self.random = [it for it in self.items if it[1].startswith("rand")]

    def __len__(self):
        return self.n

    def load(self, target_file, key):
        z = np.load(target_file, allow_pickle=True)
        t = np.load(self.tile_dir / Path(target_file).name, allow_pickle=True)
        kind, i = re.match(r"([a-z]+)(\d+)", key).groups()
        tile = dict(im=decode(t[kind][int(i)]), xy=z[f"{key}_xy"], v=z[f"{key}_v"],
                    bg=z[f"{key}_bg"].astype(np.float32))
        if kind == "roi":
            tile.update(rect=z[f"{key}_rect"], elab=z[f"{key}_elab"], ebox=z[f"{key}_ebox"])
        return tile

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        pool = self.rectangles if (self.rectangles and rng.random() < 0.5) else self.random
        f, key = pool[rng.integers(len(pool))]
        return make_sample(self.load(f, key), self.atlas_um, self.crop_px, rng)


def focal_loss(logits, target, mask):
    """Centre-point focal loss (CenterNet) inside the mask, normalised by the number of cells."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = (target >= 0.999).float()
    loss = -(pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * (1 - target) ** 4 * p ** 2 * torch.log(1 - p)) * mask
    return loss.sum() / (pos * mask).sum().clamp(min=1)


def atlas_loss(outputs, cells, mask, teacher, dense, teacher_weight=5.0):
    """Focal loss on the cell maps + 5 x smooth-L1 on the teacher maps + 5 x smooth-L1 on the dense maps."""
    out_cells, out_teacher, out_dense = (o.float() for o in outputs)
    parts = {"cells": focal_loss(out_cells, cells, mask),
             "teacher": F.smooth_l1_loss(out_teacher, teacher, beta=0.5),
             "dense": F.smooth_l1_loss(out_dense, dense, beta=0.1)}
    return parts["cells"] + teacher_weight * (parts["teacher"] + parts["dense"]), parts


# -------------------------------------------------------------------------------------- backbone weights
def dinov3_convnext_small():
    """timm ConvNeXt-S with the DINOv3 weights from Hugging Face (facebook/dinov3-convnext-small-pretrain-lvd1689m,
    gated: accept the DINOv3 licence there first)."""
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    model = timm.create_model("convnext_small", pretrained=False, num_classes=0)
    hf = load_file(hf_hub_download("facebook/dinov3-convnext-small-pretrain-lvd1689m", "model.safetensors"))
    state = {}
    for k, v in hf.items():                                   # Hugging Face names -> timm names
        q = re.sub(r"stages\.0\.downsample_layers\.(\d)", r"stem.\1", k)
        q = re.sub(r"stages\.(\d)\.downsample_layers\.(\d)", r"stages.\1.downsample.\2", q)
        for old, new in ((".layers.", ".blocks."), ("depthwise_conv", "conv_dw"), ("pointwise_conv1", "mlp.fc1"),
                         ("pointwise_conv2", "mlp.fc2"), (".layer_norm.", ".norm.")):
            q = q.replace(old, new)
        if q.startswith("layer_norm."):
            q = "head.norm." + q.split(".")[-1]
        state[q] = v
    own = model.state_dict()
    for k in list(state):
        if k in own and state[k].shape != own[k].shape and state[k].numel() == own[k].numel():
            state[k] = state[k].reshape(own[k].shape)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if [k for k in missing if not k.startswith("head")] or unexpected:
        raise RuntimeError(f"DINOv3 ConvNeXt-S weights do not match: {missing} {unexpected}")
    return model
