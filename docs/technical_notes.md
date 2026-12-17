# Technical notes

Implementation details that matter when results are recomputed or compared.

## Coordinate frames

`regions.parquet` gives region centres in µm with the x pixel size for x and the y pixel size for y. The downstream
tile table (`downstream_tiles.parquet`) uses the y pixel size for both axes. To compare the two, convert:

    x_tile = x_region × mpp_y / mpp_x        (y is the same in both)

At Cohort A the ratio mpp_y / mpp_x is 1.0016–1.0030. After the conversion, every linked tile lies within 88.8 µm of
its region centre in x and y (none beyond 96.6 µm, half the region side), and recomputing the nearest region gives the
stored `region_row` for all but 1,408 of the 904,365 linked tiles (99.84 %; at least 99.5 % on every slide) and the same
unlinked tiles. The 1,408 tiles lie between two
overlapping regions whose distances differ by at most 0.009 µm. Without the conversion, 3.4 % of linked tiles would
fall outside 96.6 µm.

## Ties in the downstream selection

Many tiles share a score when they belong to the same region. The order among tied tiles was fixed once, with
numpy 2 on our server, and is stored in the `order <selector>|<seed>` columns of the released score table, which
`scripts/evaluate_downstream.py` uses. Recomputing ties with another sort gives slightly different numbers.

The slide order of the bootstrap is 6 interleaved shards of the sorted ranking slides (taken from `regions.parquet`
when it is present), so the bootstrap draws match ours.

## Realised coverage of the downstream budget

The budget is a share of the union area of a slide's candidate tiles ([downstream.md](downstream.md#what-the-script-does)).
The plain selection stops with the tile that reaches it; the refined selection drops damaged tiles from a larger
shortlist and can end slightly below it. With SmearLens, seed 0, the realised mean coverage is 2.005 % / 5.005 % (plain) and 1.998 % / 4.990 % (refined) at the 2 % / 5 %
budgets; refined selection falls below the nominal budget on 25 % / 14 % of slides. There is no option to force an
exact budget.

## Area weighting in the downstream composition

Selected tiles can overlap. Each tile's cell-type probabilities are weighted by its share of the selected area: the
union of selected tiles is rasterised at 3.86 µm, every raster cell is split equally among the selected tiles that
cover it, and a tile's weight is the mean of 1 / coverage over its cells, normalised over the slide.

## Features of h_π

Our runs fitted the atlas-guided head h_π on an earlier extraction of the same UNI features (cosine similarity
.99997 to `uni.npy`). `scripts/evaluate.py` reads it from `uni_first.npy` if that file is present and uses `uni.npy`
otherwise; both give the same result at A → A (AUC .918, R@20 .88).

## How close is a retrained atlas?

We checked every step of `scripts/atlas/` against the files from which the released atlas was trained. Steps 1, 3
and 4 reproduce them exactly (tiles byte for byte, the same nucleated probabilities and DinoBloom-B embeddings).
Cellpose-SAM on a GPU is not fully deterministic: on two slides it found 99.9 % of the same objects, and the focus and
glass maps were identical. In step 5 the DinoBloom-B heads have the same held-out AUCs; their probabilities differ by
at most 0.07 with a newer scikit-learn.

Training (step 6) is not bit-identical even with a fixed seed: the public `train.py` is a cleaned rewrite that draws
its random crops in a different order, and mixed-precision GPU kernels are not deterministic. We retrained once with
`scripts/atlas/train.py` on the original training files and validated with `scripts/atlas/validate.py`, next to the
released atlas and to a second run of the original training with another seed:

| Measure | Released atlas | Original training, seed 1 | Retrained with this code |
|---|---|---|---|
| Damaged-cell AUC | .943 | .948 | .941 |
| Lineage AUC | .933 | .930 | .930 |
| Detection precision / recall | .954 / .915 | .953 / .916 | .956 / .912 |
| Intact count, Spearman ρ | .99 | .99 | .99 |
| Damaged share, Spearman ρ | .89 | .88 | .86 |

The retrained atlas is close to the released one on every measure; the largest difference is in the damaged share
(ρ .86 against .88 and .89 for the two original runs).

## Cell-type probes

`scripts/train_cell_probes.py` retrains both probes from public data. On the 113 slides used for the
released probe, the retrained local probe has the same held-out accuracy as the released one (.746, balanced .706, against
.746 and .705; weight correlation .999), and the expert myelogram it writes is identical to
`expert_myelogram.csv`. (The script finds expert cells on one more slide, 114 in all; with it the accuracies are .747
and .707.) The independent probe, retrained from the Matek images, chooses the same input size
(144 px) and has the same accuracy on the Cohort A cells (.578, balanced .476, against .578 and .475; weight
correlation .9997). Small differences are expected from GPU arithmetic and library versions.
