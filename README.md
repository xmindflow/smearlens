<h1 align="center">SmearLens: Cell-Guided Region Selection for Bone Marrow Smears</h1>

<p align="center">
  Afshin Bozorgpour, Edgar Jost, Dorit Merhof
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.22482"><img src="https://img.shields.io/badge/arXiv-2612.22482-b31b1b.svg" alt="arXiv 2612.22482"></a>
  <a href="https://github.com/xmindflow/smearlens/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-GitHub%20Release-2ea44f.svg" alt="Weights"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache%202.0-blue.svg" alt="Code licence: Apache 2.0"></a>
  <a href="weights/LICENSE.md"><img src="https://img.shields.io/badge/Weights-CC%20BY--NC%204.0-lightgrey.svg" alt="Weights licence: CC BY-NC 4.0"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab.svg" alt="Python 3.12">
</p>

<p align="center">
  <img src="docs/images/multiscale.jpg" alt="From the whole smear to single cells" width="100%">
</p>

<p align="center"><sub><em>From a whole bone marrow smear to single cells: the levels SmearLens works on.</em></sub></p>

## Contents

- [Overview](#overview)
- [Quick start](#quick-start)
- [Method](#method)
- [Results](#results)
- [Pretrained weights](#pretrained-weights)
- [Train on your own data](#train-on-your-own-data)
- [Reproduce the results on Cohort A](#reproduce-the-results-on-cohort-a)
- [Documentation](#documentation)
- [Data availability](#data-availability)
- [Repository](#repository)
- [Licence](#licence)
- [Citation](#citation)

## Overview

SmearLens selects the regions of a bone marrow smear in which to count cells. It scores every candidate region
of a whole-slide image and returns the few regions to read. Two frozen foundation encoders, UNI and DINOv3, rank the
regions against their slide and neighbourhood, guided by expert counting fields; a cell-scale concept atlas adds a
second, cell-derived ranking and re-reads only the shortlisted regions to drop those with damaged cells. Trained on
one public cohort, it ranks regions well at two other hospitals, and on that cohort the cell-type proportions of the
regions it selects agree more closely with the expert counts than those of frozen-encoder baselines. Details are in the
[paper](https://arxiv.org/abs/2612.22482).

## Quick start

### Installation

```bash
git clone https://github.com/xmindflow/smearlens && cd smearlens
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt     # versions used for the paper (CUDA 12.4)
uv pip install -e .                    # add ".[atlas]" to train the atlas, ".[data]" to download from IDC
python scripts/download.py             # the atlas (137 MB) and the Cohort A table
```

You also need:
- **OpenSlide**, installed on the system (for example `apt install openslide-tools`).
- **Access to the two encoders.** UNI and DINOv3 are not part of this repository. Request access on their Hugging
  Face pages, [MahmoodLab/uni](https://huggingface.co/MahmoodLab/uni) and
  [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), and
  log in with `hf auth login`. Their weights are then downloaded automatically on the first run.

`scripts/download.py` checks every file against the SHA-256 hash in `weights/MANIFEST.json`, so a broken download
is noticed at once. [uv](https://docs.astral.sh/uv/) is a fast replacement for pip; plain `pip` works the same way.

The Cohort A slides are public and are downloaded from the NCI Imaging Data Commons, see [docs/data.md](docs/data.md).
They are only needed to retrain or evaluate, not to run SmearLens on your own slides.

### Select regions on a slide

```bash
smearlens /path/to/slide.svs --k 4 --out results
```

This writes `results/<slide>_regions.csv`, with one row per candidate region:

| Column | Content |
|---|---|
| `x_um`, `y_um` | centre of the region, in µm |
| `h_sup`, `h_pi`, `alpha`, `fused`, `smearlens` | the scores (`smearlens` is the final score s′) |
| `shortlisted` | the γK regions re-read by the atlas |
| `n intact`, ..., `damaged share` | atlas measurements of the shortlisted regions |
| `selected` | the K regions to read |

With `--cells`, SmearLens also writes `results/<slide>_cells.csv`: every nucleated cell that the atlas finds in the
K selected regions, with its position in µm, its state (intact, smudge, damaged, unfit) and, for intact cells, its
most likely lineage.

This needs about 3 GB of GPU memory. A slide with 7,678 candidate regions takes under three minutes on a TITAN RTX.
From Python:

```python
from smearlens.heads import SmearLensHeads
from smearlens.pipeline import score_slide

heads = SmearLensHeads.load("weights/smearlens_heads.npz")
table = score_slide("slide.svs", heads, "weights/smearlens_atlas.pt", k=4)
print(table[table.selected])
```

Any format that OpenSlide reads works, including DICOM WSI (pass the series folder).

`notebooks/demo.ipynb` walks through one public slide interactively: scores, the selected regions and the cells
that the atlas finds in them.

## Method

<p align="center">
  <img src="docs/images/method.png" alt="SmearLens overview" width="100%">
</p>

SmearLens scores every candidate region of a whole-slide image and returns the K regions to read.

1. **Cell scale.** A concept atlas (ConvNeXt-S with an FPN neck) predicts cell centres, cell states, lineages and
   image-quality maps on a 3.7 µm grid. On the training cohort, a fixed rule turns its region measurements into
   pseudo-labels, which train an atlas-guided head h<sub>π</sub>.
2. **Region scale.** Two frozen encoders, UNI and DINOv3, embed every region. The embeddings are standardised within
   each slide and joined with the mean embedding of the region's neighbourhood. Expert-guided linear heads, trained on
   expert counting fields, score each region.
3. **Selection.** The expert-guided and atlas-guided rankings are fused with a per-slide weight set by how much the two
   encoders agree. A raise-only neighbourhood step lifts regions inside good zones. Finally, the atlas re-reads the γK
   best regions at native resolution and keeps the K with the lowest damaged share.

Only the lifting weight β is tuned, by cross-validation on the training cohort. The equations are in
`smearlens/heads.py` and the full description is in the [paper](https://arxiv.org/abs/2612.22482).

### The concept atlas

<p align="center">
  <img src="docs/images/atlas.jpg" alt="Atlas outputs on two regions" width="100%">
</p>

<p align="center"><sub><em>Atlas outputs for a high-ranked region (top) and one with many smudged and damaged cells (bottom).</em></sub></p>

## Results

### Region ranking across hospitals

Mean within-slide AUC of the region ranking, for models trained on Cohort A. B and C come from two other hospitals with
different preparation, staining and scanners. The reference is the expert counting fields at A and B, and annotated
cells at C.

| Method | A (source, 182 slides) | B (external, 9 slides) | C (external, 28 slides) | External mean |
|---|:---:|:---:|:---:|:---:|
| TCNet, fine-tuned | .837 | .681 | .751 | .716 |
| ALLocate CNN, fine-tuned | .877 | .698 | .758 | .728 |
| UNI, frozen + linear head | .882 | .711 | .713 | .712 |
| DINOv3, frozen + linear head | .878 | .703 | .706 | .705 |
| Phikon-v2, frozen + linear head | .887 | .674 | .783 | .729 |
| UNI2-h, frozen + linear head | .881 | .753 | .765 | .759 |
| **SmearLens** | **.918** | **.802** | **.815** | **.809** |

<p align="center">
  <img src="docs/images/transfer.png" alt="In-domain versus cross-cohort AUC" width="100%">
</p>

<p align="center"><sub><em>In-domain versus cross-cohort AUC, (a) trained on Cohort A and (b) averaged over training on each cohort. Error bars: SD over seeds.</em></sub></p>

### Atlas refinement

Ranking alone favours busy regions, some of which hold broken cells. The atlas therefore re-reads a short list of the
best regions (γ × K) and keeps the K with the least damage. At Cohort A with K = 4:

| Selection | Regions re-read | Time per slide | Intact cells per region | Damaged share | Sparse regions |
|---|:---:|:---:|:---:|:---:|:---:|
| Expert counting fields | – | – | 36.1 | .075 | .219 |
| UNI2-h + linear head, top four | 0 | 0 | 34.8 | .080 | .231 |
| SmearLens, top four | 0 | 0 | 42.5 | .086 | .166 |
| SmearLens, refined (γ = 2) | 8 | 2.8 s | **45.7** | **.066** | **.152** |

<p align="center"><sub><em>Intact cells are counted by the atlas; the damaged share comes from a separate cell-type probe. Sparse regions have fewer than 10 intact cells. Time on one RTX A5000.</em></sub></p>

### Examples on public slides

<p align="center">
  <img src="docs/images/overview.jpg" alt="SmearLens score on a Cohort A slide" width="80%">
</p>

<p align="center"><sub><em>A smear and its SmearLens score map. Red: the four selected regions (boxes enlarged 4×). Green: expert counting fields.</em></sub></p>

<p align="center">
  <img src="docs/images/gallery.jpg" alt="Regions from four bands of the ranking" width="100%">
</p>

<p align="center"><sub><em>Regions of two slides from four bands of the ranking, best on the left. Examples chosen by eye. Scale bar: 50 µm.</em></sub></p>

## Pretrained weights

| File | Size | Content | Where |
|---|---|---|---|
| `smearlens_heads.npz` | 7 MB | expert-guided and atlas-guided heads, trained on all 182 Cohort A slides (β = .25) | `weights/` and the [release](https://github.com/xmindflow/smearlens/releases/tag/v1.0.0) |
| `smearlens_atlas.pt` | 137 MB | concept atlas, trained on 62 other Cohort A slides | the [release](https://github.com/xmindflow/smearlens/releases/tag/v1.0.0), fetched by `scripts/download.py` |
| `cell_probes.npz` | 0.4 MB | local and independent cell-type probes of the downstream evaluation ([docs/downstream.md](docs/downstream.md#the-cell-type-probes)) | `weights/` and the release |

All are trained on public data only: Cohort A, and for the independent probe the bone-marrow cell set of Matek et
al. (2021). SHA-256 hashes are in `weights/MANIFEST.json`. The weights are for
research only and not for clinical use.

## Train on your own data

Prepare a cohort folder as described in [docs/data.md](docs/data.md):
- `regions.parquet` with your expert labels
- the encoder features (`scripts/extract_features.py`)
- the atlas measurements and pseudo-labels (`scripts/extract_features.py --atlas weights/smearlens_atlas.pt`)

Then:

```bash
python scripts/train_heads.py --data data/mycohort --out weights/mycohort_heads.npz
smearlens slide.svs --heads weights/mycohort_heads.npz
```

The released heads were trained with exactly this command on all 182 Cohort A slides.

The atlas can also be trained again, from public Cohort A data only, with the seven scripts in `scripts/atlas/`. The
steps and a check against the released atlas are in [docs/atlas.md](docs/atlas.md#training-the-atlas).

## Reproduce the results on Cohort A

### Downstream results in two commands

The comparison of the selected regions with the expert myelogram (models trained on
Cohort A) can be recomputed from released intermediate data. This needs neither the slides nor the encoders and takes
about a minute on a CPU:

```bash
python scripts/download.py --downstream
python scripts/evaluate_downstream.py --cohort data/A
```

Add `--matched` to give every selector the same atlas refinement. Details: [docs/downstream.md](docs/downstream.md).

### From the slides

These steps use public data only and start from the whole-slide images. Steps 1 to 3 prepare the data. Step 5 needs
the scores of step 4; steps 4, 6, 7 and 8 do not depend on each other.

1. Install, download the weights and the Cohort A table ([Installation](#installation)).
2. Download the slides from IDC ([docs/data.md](docs/data.md#download-from-idc)).
3. Embed the candidate regions: `python scripts/extract_features.py --cohort data/A --slides slides`.
4. Ranking, in domain: `python scripts/evaluate.py --data data` (AUC .918; [docs/evaluation.md](docs/evaluation.md)).
5. Four regions per slide: `python scripts/evaluate_selection.py --data data --scores results/scores.npz`.
6. Frozen-encoder baselines: `python scripts/evaluate_baselines.py --data data`.
7. The heads: `python scripts/train_heads.py --data data/A` gives the released `weights/smearlens_heads.npz`.
8. The atlas: the seven scripts in `scripts/atlas/` ([docs/atlas.md](docs/atlas.md#training-the-atlas)).

## Documentation

| Page | Content |
|---|---|
| [docs/data.md](docs/data.md) | cohorts, download from IDC, the cohort folder format |
| [docs/evaluation.md](docs/evaluation.md) | ranking, ablations, selection and frozen baselines on Cohort A |
| [docs/downstream.md](docs/downstream.md) | agreement of the selected regions with the expert myelogram; cell-type probes |
| [docs/atlas.md](docs/atlas.md) | the concept atlas, its validation and training |
| [docs/technical_notes.md](docs/technical_notes.md) | coordinate frames, tie-breaking, numerical details |

## Data availability

Cohort A is public (Höfener et al., 2025; NCI Imaging Data Commons, CC BY 4.0). Cohorts B and C are institutional
clinical datasets and are unavailable for public distribution. To use your own cohort, see
[docs/data.md](docs/data.md#folder-format-of-a-cohort) (preparation), [Train on your own data](#train-on-your-own-data),
and the evaluation of [region scores](docs/evaluation.md#your-own-cohort) and of the
[downstream myelogram](docs/downstream.md#your-own-cohort).

## Repository

| Path | Content |
|---|---|
| `smearlens/slide.py` | reading slides, tissue lattice of candidate regions |
| `smearlens/encoders.py` | UNI and DINOv3 region encoders |
| `smearlens/atlas.py` | concept atlas network, region measurements and cell detection |
| `smearlens/atlas_training.py` | atlas label groups, training targets and loss |
| `smearlens/heads.py` | slide standardisation, neighbourhood context, heads, fusion, lifting, refinement, pseudo-labels |
| `smearlens/metrics.py` | per-slide AUC, slide folds |
| `smearlens/pipeline.py`, `smearlens/cli.py` | one slide end to end, command line |
| `scripts/` | download, feature extraction, training of the heads and cell-type probes, evaluation of ranking, selection, baselines and the downstream myelogram, downstream tile tables |
| `notebooks/demo.ipynb` | SmearLens on one public slide, step by step |
| `scripts/atlas/` | atlas training from public data: tiles, Cellpose-SAM objects, teachers, training, validation |
| `docs/` | data, atlas, evaluation, downstream evaluation, technical notes; `docs/figures/` holds the script and region lists behind the figures above |
| `weights/` | trained heads, cell-type probes, hashes and licences (the atlas is downloaded here) |

## Licence

- **Code:** Apache License 2.0 (`LICENSE`).
- **Trained weights:** CC BY-NC 4.0 (`weights/LICENSE.md`). The atlas is fine-tuned from DINOv3 and is also subject
  to the DINOv3 License (copy in `weights/DINOV3_LICENSE.md`).
- **Encoders:** UNI and DINOv3 are not included. They come under their own terms (`NOTICE.md`).
- **Cohort A data:** CC BY 4.0 (Höfener et al., 2025).

## Citation

```bibtex
@article{bozorgpour2026smearlens,
  title   = {{SmearLens}: Cell-Guided Region Selection for Bone Marrow Smears},
  author  = {Bozorgpour, Afshin and Jost, Edgar and Merhof, Dorit},
  journal = {arXiv preprint arXiv:2612.22482},
  year    = {2026}
}
```
