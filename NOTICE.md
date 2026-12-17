# Notices

SmearLens code: Copyright 2026 the SmearLens authors, Apache License 2.0 (`LICENSE`).
SmearLens weights: CC BY-NC 4.0 (`weights/LICENSE.md`).
Cohort A region table (`cohort_a_regions.parquet`, release asset) and the downstream files (`cohort_a_downstream_tiles.parquet`,
`cohort_a_downstream_scores.parquet`, `cohort_a_expert_myelogram.csv`, release assets): derived from the Cohort A data, CC BY 4.0.

## Third-party models and data

SmearLens builds on the following models and data, each under its own terms. Users must obtain and accept them separately.

| Component | Role in SmearLens | Source and terms |
|---|---|---|
| UNI ViT-L/16 (Chen et al., 2024) | frozen region encoder (view 1), features for the atlas-guided head | Hugging Face `MahmoodLab/uni`, gated; CC BY-NC-ND 4.0, research use only. Not redistributed here. |
| DINOv3 ViT-L/16 and ConvNeXt-S (Siméoni et al., 2025) | frozen region encoder (view 2); initialisation of the concept atlas | Hugging Face `facebook/dinov3-*`, DINOv3 License. The encoder is not redistributed here; `weights/smearlens_atlas.pt` is fine-tuned from the DINOv3 ConvNeXt-S weights and is therefore subject to the DINOv3 License as well (copy in `weights/DINOV3_LICENSE.md`). |
| Cellpose-SAM (Pachitariu et al., 2025), DinoBloom-B (Koch et al., 2024) | teachers for auxiliary atlas targets during training only; DinoBloom-B also embeds the tiles of the downstream evaluation | their respective licences; not needed at inference. |
| Bone-Marrow-Cytomorphology_MLL_Helmholtz_Fraunhofer (Matek et al., 2021) | training data of the independent cell-type probe in `weights/cell_probes.npz` | TCIA, CC BY 4.0. |
| Bone marrow WSI pediatric leukemia cohort (Höfener et al., 2025) | Cohort A: training data of the released heads and the atlas | CC BY 4.0. |

Cohorts B and C of the paper are patient data and are not distributed; nothing derived from their images is contained in the released weights.
