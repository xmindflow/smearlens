# The concept atlas

The atlas measures the cellular content of a region: how many intact, smudged and damaged nucleated cells it holds,
their lineage, and whether the area is in focus, thick or mostly glass. SmearLens uses it twice:

1. **Pseudo-labels for h_π.** On the training cohort, the atlas measures every candidate region, and a fixed rule
   marks regions that look like counting fields (`smearlens.heads.pseudo_labels`). The atlas-guided head h_π learns
   these labels from UNI embeddings, so at test time h_π needs only the embedding, not the atlas.
2. **Refinement.** At test time the atlas reads only the γK best regions (γ = 2) at full resolution. The K with the
   lowest damaged share are selected.

![Atlas outputs on two regions](images/atlas.jpg)

*Atlas outputs on two regions of public Cohort A slides. From left: the region, intact and smudged/damaged cell centres
from the head trained on expert cell labels, the damage map of the teacher head, and the glass and focus maps.*

The released checkpoint is `weights/smearlens_atlas.pt` (34 M parameters). Inference code: `smearlens/atlas.py`;
training code: `smearlens/atlas_training.py` and `scripts/atlas/` (see [Training the atlas](#training-the-atlas)).

## Network

- **Input:** 0.46 µm/px RGB.
- **Backbone:** the stem and first three stages of ConvNeXt-S (strides 4, 8 and 16; 96, 192 and 384 channels),
  initialised with the DINOv3 ConvNeXt-S weights (`facebook/dinov3-convnext-small-pretrain-lvd1689m`).
- **Neck:** 1×1 convolutions map strides 8 and 16 to 128 channels. The coarser map is upsampled and added, then a
  3×3 and a 1×1 convolution give a 128-channel map on a 3.68 µm grid.
- **Output heads** (1×1 convolutions):

| Group | Outputs | Target during training |
|---|---|---|
| Cell maps (15) | intact, smudge, damaged, unfit, artifact, megakaryocyte, platelet, spicule, any object, blast, promyelocyte/myelocyte, metamyelocyte/band/segmented, erythroid, lymphocyte/plasma cell, monocyte | expert cell centres (Gaussian peaks, σ = one grid cell), centre-point focal loss inside the exhaustively annotated rectangles |
| Teacher maps (15) | nucleated object, red cell, touching nucleated object, dark compact nucleus, cell state (4) and lineage (7) of nucleated objects | Cellpose-SAM objects weighted by a nucleated-cell classifier, and DinoBloom-B state and lineage heads; smooth-L1 loss, weight λ = 5 |
| Dense maps (4) | glass, unresolved stain, object cover, focus | image statistics on the same grid; smooth-L1 loss, weight λ = 5 |

A cell is a 3×3 local maximum of a cell map with probability above 0.5.

## Training data

All atlas training data come from Cohort A (public, CC BY 4.0). The atlas uses **62 annotated slides that are
disjoint from the 182 ranking slides**, so no ranking slide was seen by the atlas.

- **Expert labels.** These are the consensus cell labels of the IDC collection, where every cell was labelled by at
  least two annotators. The 49 original classes are grouped into the 15 cell maps (blasts of all kinds → blast;
  pro-/basophilic/polychromatic/orthochromatic erythroblasts → erythroid; and so on). Labels count only inside the
  annotated rectangles, where every cell is boxed.
- **Teacher targets.** These are computed on random tiles over the whole tissue (thin, thick, edge, particles) and on
  the expert rectangles. Tiles are 768 px at 0.23 µm/px.
  1. Cellpose-SAM segments every object (no training).
  2. A gradient-boosted classifier on simple object features (size, shape, colour, darkness, contact) separates
     nucleated cells from red cells, platelets and debris. Its labels come from the expert boxes of the training
     slides (held-out AUC .999).
  3. DinoBloom-B, used frozen, embeds each nucleated object (38 µm crop, 224 px). Two logistic regressions on these
     embeddings give the cell state (intact / smudge / damaged / unfit) and the lineage. Both are trained on the
     consensus cells of the training slides.
  4. Dense maps are computed per tile: glass fraction, stained area outside objects (unresolved stain), object cover
     and Laplacian focus energy.

DinoBloom-B (Koch et al., MICCAI 2024) is a public haematology cell encoder, pretrained by its authors on public
single-cell data. Here it is only a frozen feature extractor for the teacher heads; nothing of it is in the atlas.

## Training recipe

| Setting | Value |
|---|---|
| Crops | 384 px at 0.46 µm/px; half of the samples from expert rectangles |
| Augmentation | flips only |
| Optimiser | AdamW, learning rate 1e-4 (backbone) and 5e-4 (heads), weight decay 0.05 |
| Schedule | one-cycle, 6,000 steps, batch 16 |
| Loss | focal loss (cell maps) + 5 × smooth-L1 (teacher maps) + 5 × smooth-L1 (dense maps) |

## Validation (Appendix of the paper)

On 50 held-out labelled Cohort A slides:

| Measure | Value |
|---|---|
| Damaged-cell AUC | .943 |
| Lineage AUC | .933 |
| Detection precision / recall (7,137 cells, matched within 6 µm) | .954 / .915 |

At the region level, the correlation with expert labels is .99 for the intact count and .89 for the damaged share.
On other hospitals the atlas is used without retraining:

| Cohort | Measure | Value |
|---|---|---|
| B (six labelled slides) | damaged-cell AUC | .91 |
| B | lineage AUC | .853 |
| C | bare nuclei versus intact typed cells | .915 |

Region measurements count cells and average the dense maps inside a fixed window of the atlas output grid
(`smearlens.atlas.counting_window`). Because the crop is rounded up to a multiple of 32 pixels, this window sits about
5.6 µm (1.5 grid cells) up and left of the region's centre for a 193.2 µm region. All measurements of the paper and
of the released table were made this way, and the code keeps it so that they can be reproduced; the cell export of
`smearlens --cells` uses the same window.

## Pseudo-label rule

For the regions of one slide (Eq. 4 and Appendix A of the paper), a region is pseudo-positive when all of these hold:

| Condition | Threshold |
|---|---|
| focus | at least the slide's 25th percentile |
| unresolved stain | at most the slide median |
| glass | at most 0.6 |
| intact cells | at least 8 |
| damaged share | at most T_b = .148 |
| nucleated cells | between 0.5 T_n and 1.5 T_n, with T_n = 78.5 |

Nucleated cells are counted as intact + smudged + damaged + unfit (atlas counts), both for a region and for T_n.
T_n and T_b are medians over 123 training counting fields of Cohort A; 9.0 % of the Cohort A candidates are
pseudo-positive.

## Training the atlas

The atlas can be trained again from public data only: the Cohort A slides with their expert annotations (IDC),
Cellpose-SAM, DinoBloom-B and the DINOv3 ConvNeXt-S weights. No label of ours is needed. Install the extra packages
with `uv pip install -e ".[atlas]"`, download the whole IDC collection as in [data.md](data.md) (the training slides of
the atlas are not among the 182 ranking slides; the annotation series come with the slides) and run the seven steps
in order. Every step skips slides it has already done, so it can be resumed, and steps
1, 2 and 4 take `--part i/n` to run several copies in parallel.

```bash
python scripts/atlas/make_tiles.py --slides slides --out atlas_data/tiles               # 1. tiles (CPU, ~1 h)
python scripts/atlas/segment_objects.py --tiles atlas_data/tiles --out atlas_data/objects  # 2. Cellpose-SAM (GPU, ~3 h)
python scripts/atlas/classify_objects.py                                                # 3. nucleated objects (CPU, 1 min)
python scripts/atlas/embed_cells.py                                                     # 4. DinoBloom-B (GPU, ~30 min)
python scripts/atlas/build_targets.py                                                   # 5. teacher targets (CPU, 2 min)
python scripts/atlas/train.py --out weights/my_atlas.pt                                 # 6. training (GPU, ~15 min)
python scripts/atlas/validate.py --atlas weights/my_atlas.pt                            # 7. check on held-out slides
```

The defaults of steps 3 to 7 read and write the folders under `atlas_data/` used above, and every step uses
`data/A/regions.parquet` to tell the 182 ranking slides (held out) from the training slides. Times are for one
RTX A5000 and the 114 annotated slides (64 training slides, 62 of them with consensus cells, and 50 labelled
ranking slides for validation).

| Folder | Content |
|---|---|
| `atlas_data/tiles` | per slide: 60 random tiles and the expert rectangles at 0.23 µm/px, with the consensus cells |
| `atlas_data/objects` | Cellpose-SAM objects (`<slide>.parquet`) and dense maps (`<slide>_maps.npz`) |
| `atlas_data/objects_classified` | the objects with their nucleated probability, and the classifier |
| `atlas_data/cell_embeddings` | DinoBloom-B embeddings of expert cells and nucleated objects |
| `atlas_data/targets` | teacher points, dense maps and expert cells per tile, and the DinoBloom-B cell heads |

**How close is a retrained atlas?** Steps 1–5 reproduce our training files (exactly, or up to Cellpose-SAM and
scikit-learn differences); training itself is not bit-identical, but a retrained atlas is close to the released one
on every measure. The comparison is in
[technical_notes.md](technical_notes.md#how-close-is-a-retrained-atlas).

`scripts/atlas/validate.py` on the released atlas gives exactly the numbers above (damaged-cell AUC .943, lineage AUC
.933, precision / recall .954 / .915, count correlations .99 and .89).

## Public-only variant

The atlas was trained once and is not retrained for new hospitals. To reduce the dependence on Cohort A cells, the
paper (Appendix C, "Public-only variant") also tests a cellular branch built only from public data: h_π is
removed, and the refinement uses a DinoBloom-B damaged-cell probe trained on about 30 public cytology datasets. Ranking
changes little (cross-cohort AUC .819 vs .826). Part of the downstream advantage is lost, because single-cell crops
are not marrow fields.
