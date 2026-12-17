# Downstream evaluation

Do the fields chosen by a selector give the same differential count as the experts? This needs expert myelograms,
which Cohort A has: its 36 ranking slides with at least 50 expert-labelled myelogram cells are used. The script runs
on any other cohort with the same three files ([your own cohort](#your-own-cohort)).

## Run it on Cohort A

```bash
python scripts/download.py --downstream                              # 1. tiles, region scores, myelogram, probes
python scripts/evaluate_downstream.py --cohort data/A                # 2. -> results/downstream.csv
python scripts/evaluate_downstream.py --cohort data/A --matched      #    the same refinement for every selector -> results/downstream_matched.csv
```

The script writes `results/downstream.csv` (one row per budget and selector) and `results/downstream_paired.csv`
(SmearLens minus each comparator, per-slide paired: mean, 95 % slide-bootstrap interval with 2,000 resamples, Wilcoxon
p); with `--matched`, `results/downstream_matched.csv` and `results/downstream_matched_paired.csv`. One run takes under a minute on a CPU.

## What the script does

1. **Tiles.** The candidate regions are divided into 5 × 5 tiles of 38.6 µm. At Cohort A this is a sample of each
   slide (the surroundings of the expert fields and up to 1,500 random tissue regions), not the whole smear. The
   candidate tiles are the tissue tiles (glass share below .9) outside the expert regions. A tile inherits the score of the candidate region (Chebyshev distance ≤ 96.6 µm, half
   the region side) that contains it; tiles outside every candidate region rank last.
2. **Budget.** A selector takes tiles in the order of its score until their union covers 2 % or 5 % of the union area
   of all candidate tiles (at least ten tiles). The budget is thus a share of the sampled tissue. Overlap is counted on a 3.86 µm raster.
3. **Refinement.** SmearLens takes twice the budget, removes the more damaged half by the atlas damaged share (a tile
   without a measurement counts as damaged) and refills to the budget. The comparators (UNI, DINOv3 and UNI2-h, each
   with a linear head) use their ranking alone; with `--matched` they are refined in the same way.
4. **Proportions.** The cell-type proportions of a selection are the probe probabilities of its tiles, each tile
   weighted by its share of the selected area: every 3.86 µm raster cell of the union is split equally among the
   selected tiles that cover it ([technical_notes.md](technical_notes.md#area-weighting-in-the-downstream-composition)).
5. **Metrics,** per slide, then averaged over the slides:
   - TV-L: total variation distance ½ Σ |p_k − q_k| to the expert myelogram over 10 groups, local probe;
   - TV-I: the same over 9 groups (no megakaryocytes) with the independent probe;
   - Blast: absolute error of the blast share among these 9 groups, independent probe;
   - Dmg.: damaged share estimated by the local probe.

   TV and damage are averaged over the three seeds of the heads; the blast error uses the seed mean of the blast
   share. Expert fields are the expert counting rectangles (below 10⁵ µm²); random tiles use one fixed random order
   per slide.

## Result at Cohort A

Heads trained on Cohort A:

| Budget | Selector | TV-L | TV-I | Blast | Dmg. |
|---|---|---|---|---|---|
| – | Expert fields | .165 | .257 | .219 | .076 |
| 2 % | UNI | .143 | .294 | .249 | .056 |
| 2 % | DINOv3 | .141 | .296 | .256 | .074 |
| 2 % | UNI2-h | .153 | .304 | .261 | .068 |
| 2 % | SmearLens, ranking only | .157 | .272 | .229 | .084 |
| 2 % | SmearLens | .135 | .245 | .206 | .048 |
| 2 % | Random tiles | .489 | .391 | .336 | .027 |
| 5 % | UNI | .147 | .306 | .266 | .057 |
| 5 % | DINOv3 | .147 | .312 | .273 | .067 |
| 5 % | UNI2-h | .148 | .312 | .271 | .063 |
| 5 % | SmearLens | .138 | .270 | .233 | .041 |

Paired reductions at 2 %, SmearLens against each comparator, 95 % slide-bootstrap interval:

| Comparator | TV-I reduction | Damage reduction |
|---|---|---|
| UNI | .049 [.027, .073] | .008 [.001, .016] |
| DINOv3 | .051 [.025, .079] | .025 [.015, .038] |
| UNI2-h | .058 [.031, .085] | .019 [.008, .034] |
| Expert fields | .012 [−.024, .047] | .028 [.017, .040] |
| Random tiles | .146 [.105, .184] | – |

The script also prints the Wilcoxon p-values. They mostly agree with the intervals; for damage against UNI at 2 %
the interval excludes zero while the Wilcoxon test does not (p = .15).

With `--matched`, SmearLens gives lower TV-I than every refined baseline at both budgets (Wilcoxon p < .05 against
DINOv3 and UNI2-h), and every refined baseline gives lower damage (by .003 to .012, p < .05).

The SmearLens columns of `downstream_scores.parquet` hold the region scores of our run. With
`--scores results/scores.npz`, the scores of `scripts/evaluate.py` are used instead. They give the same AUC but differ
in the last digits for some regions, and ties are then broken in row order, so a few tiles change (at 2 %: TV-L
.134, TV-I .246, blast .207, damage .048).

Many tiles share a score (all tiles of one region), and the order of such ties decides which of them fill the budget.
`np.argsort` breaks ties differently in different numpy versions, so the Cohort A tile table stores the tile order of
our run for each selector (columns `order …`), and the script uses it. Without these columns, results can differ in
the third decimal.

## The files

| File | Content |
|---|---|
| `downstream_tiles.parquet` | one row per tile: `slide`, `x_um`, `y_um`, `tissue`, `in_expert_region` (inside any expert region; excluded from the candidates), `in_counting_field` (inside an expert counting rectangle), `region_row` (row of `regions.parquet` of the candidate region that contains the tile, −1 if none), `atlas_damaged_share` (NaN if not measured), the 12 group probabilities of each probe (`local <group>`, `independent <group>`), optionally the tile order of each selector (`order <selector>\|<seed>`) |
| `downstream_scores.parquet` | `region_row` and one score column per selector and seed, `<selector>\|<seed>`; SmearLens is `SL` |
| `expert_myelogram.csv` | `slide`, `n_myelo` (number of expert myelogram cells) and the share of each of the 10 myelogram groups |
| `weights/cell_probes.npz` | the two probes: `local/…` and `independent/…`, each with `W` (5 folds × 12 groups × 768), `b`, `mu`, `sd`, `names` and `acc` |

At Cohort A the tiles table holds 952,600 tiles of the 36 slides, `x_um` and `y_um` in µm with the DICOM row spacing
for both axes, and the scores cover the 39,694 candidate regions of these slides (heads trained on A, seeds 0–2).

`python scripts/check_downstream_tiles.py --cohort data/A --slides slides --slide <id>` recomputes the probe columns
of 200 tiles of a slide from the image, with DinoBloom-B and `weights/cell_probes.npz`. On two slides the largest
difference to the table was .001 and the most probable group was the same for every tile.

## Your own cohort

Put the three files in a cohort folder (e.g. `data/X/`) and run
`python scripts/evaluate_downstream.py --cohort data/X`. The group names must be those of the probes (below). The
selectors are read from the score columns, so any number of comparators and seeds works; `SL` is required. A slide needs
an expert myelogram of at least 50 cells. Slides with fewer than ten tissue tiles in expert counting fields are left
out of the expert-field rows only; the column `slides` of the output gives the number of slides behind each row.

- **Tiles:** `scripts/make_downstream_tiles.py --cohort data/X --slides <slides> [--annotations <dir>]` builds
  `downstream_tiles.parquet` from the slides and `regions.parquet`: 5 × 5 tiles per candidate region, the
  expert regions, the link to the candidate regions, the damaged share of the linked region (if `extract_features.py --atlas` was run) and both
  probes. It is a simpler version of our Cohort A pipeline (see the next point), so a rebuilt Cohort A table is
  close to the released one, not identical (on two slides, the mean cell-type proportions differ by a total variation
  distance below .01). With your own expert cells you can train a local probe (below).
- **Region scores:** score the rows of `regions.parquet` as shown in
  [evaluation.md](evaluation.md#your-own-cohort) and save them as column `SL|0`, next to `region_row` (the row number).
  Add one column `<selector>|<seed>` per comparator.
- **Atlas damaged share:** smudged and damaged cells over intact, smudged and damaged cells, as the atlas measures
  them around the tile (`smearlens.atlas.measure_regions` measures it on any crop). For the released Cohort A table it
  was read per tile from whole-slide atlas maps, which are not included; `make_downstream_tiles.py` uses the share
  of the linked candidate region instead.

## The cell-type probes

Both probes are multinomial logistic regressions (C = 0.5, balanced class weights) on the DinoBloom-B class token of
a 38.6 µm tile at 224 px, scaled to unit length and standardised with the training mean and SD. They predict 12
groups: blast, promyelocyte, myelocyte/metamyelocyte, neutrophil band/segmented, eosinophil lineage, basophil lineage,
monocyte, lymphocyte/plasma, erythroid, megakaryocyte, and two groups outside the myelogram, `_damaged` and
`_non-nucleated/other`.

- **Local probe.** Trained on the expert cells of the 113 Cohort A slides that have them (26,789 consensus cells
  in the 12 groups), each embedded from a tile centred on
  the cell, in five slide folds (crc32 of the slide id modulo 5). Every slide is scored by the model of the fold that
  did not see it. Held-out accuracy .75, balanced accuracy .70.
- **Independent probe.** Trained on the bone-marrow single-cell set of Matek et al. (2021), at most 4,000 cells per
  Matek class; no Cohort A cell or region is involved. The 250 px crops are resized and reflect-padded to 224 px; the
  size (224, 176 or 144 px) was chosen without labels, as the one whose mean embedding is closest to the mean
  embedding of Cohort A cells. The set has no megakaryocytes, so that logit is fixed at −30. Balanced accuracy on the
  Cohort A expert cells .48.
- **Expert myelogram.** The consensus cells of each slide counted by group; the 10 myelogram groups are normalised
  to shares, and `n_myelo` is their number.

The expert cells lie inside the expert fields, which favours the expert fields in these comparisons.

### Training the probes and the expert myelogram

`scripts/train_cell_probes.py` trains both probes and writes the expert myelogram from public data. Download first:

- the Cohort A slides and their annotation series from IDC ([data.md](data.md#download-from-idc));
- for the independent probe, the bone-marrow cytomorphology set of Matek et al. (2021) from The Cancer Imaging
  Archive: https://doi.org/10.7937/TCIA.AXH3-T579 (folder `BM_cytomorphology_data`, one folder per class).

```bash
# 1. embed every consensus cell of the Cohort A slides with DinoBloom-B (GPU)
python scripts/train_cell_probes.py cells --slides slides --out work/cells
# 2. local probe (five slide folds) and the expert myelogram
python scripts/train_cell_probes.py local --cells work/cells --out weights/my_cell_probes.npz \
    --myelogram data/A/my_expert_myelogram.csv
# 3. independent probe, trained on the Matek cells only (added to the same file)
python scripts/train_cell_probes.py independent --cells work/cells \
    --matek <path>/BM_cytomorphology_data --out weights/my_cell_probes.npz
```

`cells` reads the annotations from each slide folder; pass `--annotations <dir>` if they are stored elsewhere. The
Cohort A cells are used by `independent` only to choose the crop size, never as labels. DinoBloom-B is downloaded
from Zenodo; `--dinobloom <file>` uses a local copy. Retrained on the public data, the local probe matches the
released one and the myelogram is identical ([technical_notes.md](technical_notes.md#cell-type-probes)).
