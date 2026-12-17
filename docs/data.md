# Data

## Cohorts of the paper

| Cohort | Source | Scanner, resolution | Slides | Candidate regions (positive) | Public |
|---|---|---|---|---|---|
| A | Paediatric leukaemia cohort, Höfener et al. 2025 | 3DHistech Pannoramic, 0.11 µm/px | 182 | 133,359 (2,576) | yes, CC BY 4.0 |
| B | In-house hospital cohort | Leica Aperio Versa, 0.55 µm/px | 9 | 18,471 (779) | no |
| C | In-house hospital cohort | Aperio format, 0.086 µm/px | 28 | 57,720 (3,111 at k = 3) | no |

Cohorts B and C are patient data. Neither their images nor anything derived from them can be shared, and the
released weights were trained without them.

## Cohort A

The slides and annotations are public:

- NCI Imaging Data Commons (IDC), collection `bonemarrowwsi_pediatricleukemia`: 246 slides as DICOM WSI, with expert
  regions and consensus cell labels as DICOM annotations.
  https://portal.imaging.datacommons.cancer.gov/collections/bonemarrowwsi_pediatricleukemia
- Zenodo: https://doi.org/10.5281/zenodo.17486627
- Paper: Höfener et al., *From Data to Diagnosis: A Large, Comprehensive Bone Marrow Dataset and AI Methods for
  Childhood Leukemia Prediction*, arXiv:2509.15895, 2025.

### Download from IDC

```bash
uv pip install idc-index
# all 246 slides (about 2.4 TB); one folder per slide (PatientID), DICOM series inside
idc download bonemarrowwsi_pediatricleukemia --download-dir slides --dir-template "%PatientID"
```

To download only the 182 slides of the paper, take the slide ids from the Cohort A table (below) and download them
one by one: `idc download <PatientID> --download-dir slides --dir-template "%PatientID"` (the ids in the table are
IDC PatientIDs). OpenSlide opens a DICOM series when you pass its folder or any of its files.

Each slide folder also holds the annotation series of that slide (expert rectangles and consensus cell boxes, as
DICOM annotations). The atlas training scripts read them from there; nothing has to be converted
(see [atlas.md](atlas.md#training-the-atlas)).

### The Cohort A table

`python scripts/download.py` saves `data/A/regions.parquet`: the 133,359 candidate regions of the paper, one row each.

| Column | Meaning |
|---|---|
| `slide` | IDC PatientID of the slide |
| `x_um`, `y_um` | centre of the region in micrometres, full-resolution frame |
| `region_um` | side of the square region (193.2 µm) |
| `fold` | cross-validation fold of the slide (crc32 of the id modulo 5) |
| `positive` | the centre lies inside an expert counting field (expert region < 0.1 mm²) |
| `valid` | the region is used for training and evaluation (always true at Cohort A) |
| `pseudo` | atlas pseudo-label π(r) |
| `n intact`, `n smudge`, ... | cells per class counted by the atlas inside the region |
| `n intact separated` | intact cells with no other detection within 7.4 µm |
| `d glass`, `d unresolved`, `d object cover`, `d focus` | mean of the dense atlas maps inside the region |

The candidates are 193.2 µm squares on a lattice with a step of about 88.8 µm over the tissue (88.5–88.8 µm measured on the slides) (tissue share ≥ 0.3 in a
1.83 µm/px overview). The full lattice of one slide has about 35,000 squares; the table holds the candidate pool of
the paper, a subset of this lattice with on average 733 squares per slide. The subset was drawn in two parts:

1. **Around the expert fields:** every lattice square centred in an expert counting field, together with the
   lattice squares around it. These form contiguous groups of overlapping squares and contain all positives.
2. **Random tissue:** 1,500 tissue squares per slide drawn at random (seeded by the slide id), each kept as a
   single square.

Squares with too little tissue were then removed. Cohort B was sampled the same way (all squares centred in counting
fields plus 2,000 random squares per slide); the paper also reports B on its 18,000 random squares alone.

Use the table as it is to compare with the paper. The `smearlens` command on a new slide scores the full tissue
lattice instead, with a step of one region width (193.2 µm, no overlap), and does not depend on any annotation.

Then embed the regions with both encoders (a GPU is needed; UNI requires access on Hugging Face):

```bash
python scripts/extract_features.py --cohort data/A --slides slides
```

This writes `data/A/uni.npy` and `data/A/dinov3_l.npy` (row-aligned with the table), and
`python scripts/evaluate.py --data data` then gives the Cohort A result (docs/evaluation.md).

## Folder format of a cohort

Every script reads one folder per cohort:

```
data/<cohort>/regions.parquet   one row per candidate region (columns above; `pseudo` and the atlas columns are
                                needed only for the training cohort)
data/<cohort>/uni.npy           (n, 1024) UNI embeddings, same row order
data/<cohort>/dinov3_l.npy      (n, 2048) DINOv3 embeddings, same row order
```

For your own cohort, write `regions.parquet` with `slide`, `x_um`, `y_um`, `region_um`, `fold`, `positive` and
`valid`. Then run `scripts/extract_features.py --atlas weights/smearlens_atlas.pt`, which also adds the atlas
measurements and the pseudo-labels.
