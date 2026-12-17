"""Reading whole-slide images and placing candidate regions.

Any format that OpenSlide reads works (SVS, pyramidal TIFF, MIRAX, DICOM WSI). For a DICOM series, pass the series
folder or any one of its .dcm files. All coordinates are micrometres in the frame of the full-resolution level.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np

REGION_UM = 193.2       # side of a candidate region
ENCODER_UM = 176.64     # side of the centred crop that the encoders see, resized to 224 x 224 pixels
OVERVIEW_UM = 1.8333    # pixel size of the overview used to find tissue
MAX_OVERVIEW_READ = 400_000_000   # pixels read at once for the overview (about 1.6 GB as RGBA)


def open_slide(path):
    import openslide
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "**", "*.dcm"), recursive=True), key=os.path.getsize)
        if not files:
            raise FileNotFoundError(f"no .dcm file under {path}")
        path = files[-1]
    return openslide.OpenSlide(path)


def pixel_size(slide, override=None):
    """(x, y) micrometres per pixel of the full-resolution level, from the file unless given."""
    if override is not None:
        return (float(override), float(override)) if np.isscalar(override) else tuple(override)
    import openslide
    x = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    y = slide.properties.get(openslide.PROPERTY_NAME_MPP_Y)
    if x is None and y is None:
        raise ValueError("the slide has no pixel size; pass it with --mpp")
    return float(x or y), float(y or x)


def _level_for(slide, target_um, mpp):
    """Coarsest pyramid level that is at least as fine as target_um in both axes."""
    ok = [i for i, d in enumerate(slide.level_downsamples) if d * max(mpp) <= target_um * 1.01]
    return max(ok) if ok else 0


def _rgb(slide, x0, y0, level, w, h):
    """RGB pixels with transparent areas (outside the scan) set to white."""
    a = np.asarray(slide.read_region((x0, y0), level, (w, h)).convert("RGBA")).astype(np.float32)
    alpha = a[..., 3:4] / 255.0
    return (a[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)


def read_square(slide, x_um, y_um, size_um, out_px, mpp):
    """Square crop of side size_um centred at (x_um, y_um), resized to out_px x out_px."""
    level = _level_for(slide, size_um / out_px, mpp)
    ds = slide.level_downsamples[level]
    w, h = int(round(size_um / (mpp[0] * ds))), int(round(size_um / (mpp[1] * ds)))
    x0 = int(round(x_um / mpp[0])) - int(w * ds) // 2
    y0 = int(round(y_um / mpp[1])) - int(h * ds) // 2
    return cv2.resize(_rgb(slide, x0, y0, level, w, h), (out_px, out_px), interpolation=cv2.INTER_AREA)


def overview(slide, mpp, target_um=OVERVIEW_UM):
    """Whole slide at target_um per pixel."""
    level = _level_for(slide, target_um, mpp)
    w, h = slide.level_dimensions[level]
    ds = slide.level_downsamples[level]
    fx, fy = mpp[0] * ds / target_um, mpp[1] * ds / target_um
    if w * h <= MAX_OVERVIEW_READ:
        return cv2.resize(_rgb(slide, 0, 0, level, w, h), None, fx=fx, fy=fy, interpolation=cv2.INTER_AREA)
    # A slide without a pyramid level near target_um: read the level in horizontal strips, so memory stays bounded.
    # Strip edges fall within one source pixel of where the single resize puts them.
    W, H = int(round(w * fx)), int(round(h * fy))
    out, rows = np.empty((H, W, 3), np.uint8), max(1, MAX_OVERVIEW_READ // w)
    step = max(1, int(rows * fy))
    for j0 in range(0, H, step):
        j1 = min(H, j0 + step)
        y0, y1 = int(np.floor(j0 / fy)), min(h, int(np.ceil(j1 / fy)))
        strip = _rgb(slide, 0, int(round(y0 * ds)), level, w, y1 - y0)
        out[j0:j1] = cv2.resize(strip, (W, j1 - j0), interpolation=cv2.INTER_AREA)
    return out


def tissue_lattice(img, img_um, step_um=REGION_UM, region_um=REGION_UM, min_tissue=0.3, dark=215):
    """Centres (n, 2) in um of the lattice squares whose share of tissue pixels (grey value < dark) is >= min_tissue."""
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    w, step = int(region_um / img_um), max(1, int(round(step_um / img_um)))
    centres = []
    for py in range(0, grey.shape[0] - w, step):
        for px in range(0, grey.shape[1] - w, step):
            if (grey[py:py + w, px:px + w] < dark).mean() >= min_tissue:
                centres.append(((px + w / 2) * img_um, (py + w / 2) * img_um))
    return np.array(centres, dtype=np.float64).reshape(-1, 2)
