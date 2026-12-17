# Evaluation

The commands below run on Cohort A. The evaluation scripts follow the paper's design and read the folders `A`, `B`
and `C` under `--data`; for other data see [your own cohort](#your-own-cohort).

## Steps for Cohort A

Download first, then extract the features, then evaluate; every later step reads the files of the earlier ones.

```bash
python scripts/download.py                                   # 1. weights and data/A/regions.parquet
idc download bonemarrowwsi_pediatricleukemia --download-dir slides --dir-template "%PatientID"   # 2. slides
python scripts/extract_features.py --cohort data/A --slides slides                             # 3. data/A/uni.npy, dinov3_l.npy
python scripts/evaluate.py --data data                                                         # 4. results/
```

See [data.md](data.md) for the data and the folder format. Feature extraction reads 133,359 crops from the 182
slides (176.64 µm centred crops at 224 px, area resampling). On a test slide (517 regions), re-extracted features
agree with our features with a median cosine similarity of 0.9997 for UNI and 0.998 for DINOv3. The tables below were
computed from our features; we have not re-run them from features re-extracted for all 182 slides, so small
differences in the third decimal are possible.

## Protocol

- **Expert-guided heads**
  - In domain: out of fold, with the slide folds of the table (crc32 of the slide id modulo 5; at Cohort B, three
    folds that keep the slides of a case together).
  - For the other cohorts: one model per seed, fitted on a random 80 % of the training cohort's regions.
- **Atlas-guided head h_π:** always trained at Cohort A on the atlas pseudo-labels. Out of fold at A, each fold's
  model is fitted on a random 80 % of the other folds' regions (seeded like the other heads); for B and C, one model
  per seed on a random 80 % of Cohort A. The expert-guided heads use the full training folds in domain (see also
  [technical_notes.md](technical_notes.md#features-of-h_π)).
- **Lifting weight β:** chosen only by cross-validation on the training cohort, never on a test cohort. The selected
  values are stored per training cohort, seed and fold in `scripts/beta_cv.csv`. The final models use .25 when
  trained on A, 1 when trained on B and .75–1 when trained on C.
- **Cohort C endpoint:** a region is positive with at least three annotated cells and negative with none. Regions
  with one or two cells are scored but excluded from the metric (`valid = False`). 27 of the 28 slides have both
  positive and negative regions and are scored.
- **Metrics:** AUC within each slide and R@20, averaged over slides; mean over three seeds (0, 1, 2).

## Result

Output of `python scripts/evaluate.py --data data` with all three cohorts (with Cohort A alone, only the A → A row):

| Train → test | AUC | SD over seeds | R@20 |
|---|---|---|---|
| A → A | .918 | .000 | .88 |
| A → B | .802 | .000 | .61 |
| A → C | .815 | .003 | .57 |
| B → A | .842 | .002 | .72 |
| B → B | .817 | .001 | .62 |
| B → C | .771 | .002 | .51 |
| C → A | .895 | .001 | .83 |
| C → B | .832 | .001 | .68 |
| C → C | .836 | .000 | .63 |

R@20 is the share of a slide's positives among its top 20 % of candidates (`smearlens.metrics.recall_at`). In-domain
mean .857, cross-cohort mean .826. The run takes about 15 minutes on 9 CPU cores.

## Ablations without lifting and without neighbour information

SmearLens uses the neighbours of a region (the other candidates centred within two region widths) for the context
view and for lifting. Both can be switched off:

```bash
python scripts/evaluate.py --data data                    # full SmearLens -> results/
python scripts/evaluate.py --data data --no-lifting       # beta = 0 -> results/no_lifting/
python scripts/evaluate.py --data data --no-neighbours    # no region has neighbours -> results/no_neighbours/
```

With `--no-neighbours`, the context input becomes the region itself and lifting does nothing, so every head sees only
the features of its own region.

| | Full | No lifting | No neighbour information |
|---|---|---|---|
| A → A | .918 | .918 | .914 |
| A → B | .802 | .794 | .777 |
| A → C | .815 | .815 | .815 |
| B → B | .817 | .810 | .754 |
| C → B | .832 | .811 | .784 |
| In-domain mean | .857 | .855 | .834 |
| Cross-cohort mean | .826 | .822 | .811 |

## Released heads

`python scripts/train_heads.py --data data/A` trains on all 182 Cohort A slides with seed 0 and selects β by
five-fold cross-validation (β = .25). The released file `weights/smearlens_heads.npz` was made this way.
Re-running it from the Cohort A table gives β = .25 and heads whose scores are identical to the released file
(maximum absolute difference 0).

## Four regions per slide

`scripts/evaluate.py` also saves the score of every region (`results/scores.npz`). From these,
`python scripts/evaluate_selection.py --data data --scores results/scores.npz` selects four regions per Cohort A
slide, as the `smearlens` command does: the four best non-overlapping regions, and the refined selection in which the
atlas re-reads the γK best and keeps the K with the lowest damaged share. It reports the share of selected regions
inside expert counting fields, the intact cells per region, the atlas damaged share and the share of sparse regions
(fewer than 10 intact cells), averaged over three seeds.

| Selection | Regions read by the atlas | Counting-field share | Intact cells | Atlas damaged share | Sparse |
|---|---|---|---|---|---|
| top four | 0 | .186 | 42.4 | .159 | .166 |
| refined, γ = 2 | 8 | .141 | 45.8 | .083 | .151 |
| refined, γ = 3 | 12 | .110 | 46.8 | .061 | .159 |
| refined, γ = 4 | 16 | .090 | 47.4 | .050 | .161 |

## Frozen-encoder baselines

`python scripts/evaluate_baselines.py --data data --encoders uni dinov3_l` scores Cohort A with one frozen encoder
and one linear head (PCA-128 and class-balanced logistic regression on the raw embedding), the recipe of our frozen
comparators. Any other embedding saved as `data/A/<name>.npy` can be compared the same way. The
out-of-fold score of every region is saved per seed in `results/baselines/<encoder>.npz` (rows of
`regions.parquet`).

| Encoder (embedding) | AUC, A → A | SD over seeds |
|---|---|---|
| UNI (class token, `uni.npy`) | .882 | .001 |
| DINOv3 ViT-L (class and mean patch token, `dinov3_l.npy`) | .878 | .000 |

## Your own cohort

With a cohort folder in the format of [data.md](data.md#folder-format-of-a-cohort), this scores every region with the
released heads and computes the mean within-slide AUC against your labels:

```python
import numpy as np
import pandas as pd

from smearlens.heads import SmearLensHeads
from smearlens.metrics import mean_auc

t = pd.read_parquet("data/mycohort/regions.parquet")
F = {v: np.load(f"data/mycohort/{v}.npy").astype(np.float32) for v in ("uni", "dinov3_l")}
heads = SmearLensHeads.load("weights/smearlens_heads.npz")
scores = heads.scores(F, t.slide, t[["x_um", "y_um"]].to_numpy(float), float(t.region_um.iloc[0]))["smearlens"]
print(mean_auc(np.where(t.valid, scores, np.nan), t.positive.to_numpy(bool), t.slide.to_numpy()))
```

Heads trained on your cohort with `scripts/train_heads.py` work the same way, but score them on slides that were not
used for training.
