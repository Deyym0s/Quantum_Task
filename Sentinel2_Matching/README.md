# Sentinel-2 Cross-Season Image Matching

An algorithm that finds correspondences (keypoints + matches) between two **Sentinel-2**
satellite images of the same location taken at **different times of year** - for example a
winter scene and a summer scene of the same tile. The matcher is built on top of the pretrained
**LoFTR** (Local Feature TRansformer, `kornia.feature.LoFTR`, `outdoor` weights), a
detector-free deep learning architecture, combined with **MAGSAC++ RANSAC** for geometric
outlier rejection.

## Task definition

Given two RGB satellite image tiles of the same MGRS grid cell, acquired on different dates
(often different seasons - snow cover, vegetation, lighting all change), the algorithm outputs:

- a set of keypoint correspondences between the two images,
- a confidence score per match,
- a set of **inlier** matches after RANSAC-based homography fitting, and
- the estimated homography itself.

Classical hand-crafted detectors (SIFT/ORB) tend to fail under strong seasonal appearance
change, which is why this project uses a **detector-free deep learning matcher** instead: LoFTR
predicts dense correspondences directly from learned features, without relying on repeatable
low-level keypoints, which makes it more robust to snow/vegetation/illumination shifts between
seasons.

## About the model

- **Architecture:** `kornia.feature.LoFTR`, pretrained `outdoor` weights (trained on
  MegaDepth/ScanNet-style outdoor scenes; used here **zero-shot** on satellite imagery, since no
  Sentinel-2-specific pretrained matcher is publicly available).
- **Algorithm**: `src/evaluate.py` loads the pretrained LoFTR checkpoint, runs it end-to-end on our
  ground-truth synthetic pairs to measure baseline matching quality
  (`mean_matches_per_pair`, `mean_reprojection_error_px`), and saves the checkpoint locally to
  `models/sentinel2_loftr_baseline.pth` so the exact weights used for the submission are
  reproducible and don't depend on kornia's remote download at inference time.
- **Outlier rejection:** OpenCV `cv2.findHomography` with `USAC_MAGSAC`, RANSAC threshold,
  applied on top of raw LoFTR correspondences (`src/inference.py`).
- **Link to model weights:** https://drive.google.com/drive/folders/1NHM-VmjomNu21MxbNUmC5lzq7lgd3Tym?usp=sharing

## Project structure

```
Sentinel2_Matching/
├── data/
│   ├── raw/                        # you can find it on Kaggle
│   └── processed/                  # download this folder content from link above
│       ├── real_pairs/             # multi-season image pairs from identical MGRS tiles for qualitative demo
│       ├── synthetic_pairs/        # homography-warped image pairs with known GT transforms for quantitative eval
│       └── metadata/
│           ├── real_pairs.json         # cross-season pairs (no GT correspondences, for qualitative demo)
│           ├── synthetic_pairs.json    # (image_a, image_b, homography_a_to_b) pairs, used for evaluation
│           └── dataset_summary.json    # dataset statistics
├── notebooks/
│   ├── dataset_creation.ipynb      # scans .SAFE scenes, tiles them, builds real + synthetic pairs
│   └── demo_inference.ipynb        # loads the matcher and visualizes matches on real + synthetic pairs
├── reports/                        # improvement ideas report (PDF)
├── src/
│   ├── evaluate.py                 # loads pretrained LoFTR, evaluates it on synthetic_pairs.json, saves weights
│   └── inference.py                # Sentinel2Matcher class + draw_matches() used by the demo notebook
├── models/                         # sentinel2_loftr_baseline.pth is written here by evaluate.py
├── requirements.txt
└── README.md
```

The actual image tiles (`real_pairs/`, `synthetic_pairs/`) referenced by the metadata
files above are not included in the repository due to size - see the dataset link below.

## Dataset generation process

There is no ready-made dataset of Sentinel-2 image pairs with ground-truth correspondences, so
the dataset was **built from scratch** in `notebooks/dataset_creation.ipynb`, starting from the
[**"Deforestation in Ukraine from Sentinel-2 data"**](https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine)
dataset.

> **Note on how this was actually run:** the raw source dataset is ~36 GB, so instead of
> downloading it locally, `dataset_creation.ipynb` was run directly inside a **Kaggle Notebook**
> with the dataset attached as a Kaggle input - this avoids downloading the raw `.SAFE` scenes
> at all. Only the resulting processed output (tiles + pair metadata, a few GB) was then
> downloaded from the Kaggle Notebook's output and used locally for evaluation/demo.

**1. Scene indexing.** Every `.SAFE` product's `TCI` (true-color RGB composite) file is located,
and its MGRS tile id (e.g. `T36UYA`) and acquisition date are parsed from the folder name. Scenes
sharing the same tile id cover the same geographic footprint, which is what makes them
pairable across dates.

**2. Tiling.** Each full-resolution scene is cut into `768x768` px tiles with `128` px overlap.
Tiles that are more than 5% black/no-data pixels (common near scene edges) are discarded.

**3. Real cross-season pairs.** Two tiles from the same grid position, same MGRS tile, but at
least `2` months apart in acquisition date are paired together. These pairs reflect genuine
seasonal appearance change (snow, vegetation, sun angle) but have **no ground-truth
correspondences** - they are used purely for **qualitative** visual inspection of the matcher.

**4. Synthetic pairs with exact ground truth.** For a sample of tiles, a random homography
(rotation up to 15°, scale jitter up to ±15%, translation up to ±10% of tile size, slight
perspective warp) is applied to generate a `(original, warped)` pair with an exactly known
transform. These pairs are what `src/evaluate.py` uses for **quantitative evaluation**
(reprojection error against ground truth).

**Resulting dataset statistics** (from `data/processed/metadata/dataset_summary.json`):

| Definition              | Value |
|-------------------------|---|
| Scenes indexed          | 50 |
| MGRS tiles covered      | 2 |
| Tiles saved             | 1,603 |
| Real cross-season pairs | 369 |
| Synthetic (GT) pairs    | 120 |

**Link to the processed dataset:** https://drive.google.com/drive/folders/1NHM-VmjomNu21MxbNUmC5lzq7lgd3Tym?usp=sharing 


**Link to the raw source dataset:** https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine

## Setting up the project from scratch

### 1. Clone the repository and install dependencies

```bash
git clone https://github.com/Deyym0s/Quantum_Task.git
cd Sentinel2_Matching
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

Download the processed dataset (`real_pairs/`, `synthetic_pairs/`, `metadata/`) from the Google
Drive link above and place it under `data/processed/`, **or** regenerate it yourself by running
`notebooks/dataset_creation.ipynb` - either locally against a copy of the raw
[Kaggle dataset](https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine)
(`CONFIG["dataset_root"]`), or directly inside a Kaggle Notebook with the dataset attached as an
input, which is how it was originally produced here (recommended, since the raw dataset is
~36 GB).

### 3. Evaluate and get the model weights

```bash
python src/evaluate.py
```

This loads the pretrained LoFTR `outdoor` weights, evaluates them on
`data/processed/metadata/synthetic_pairs.json`, prints the baseline metrics, and saves the
checkpoint to `models/sentinel2_loftr_baseline.pth`. Alternatively, download the same weights
file directly from the link above and place it in `models/`.

### 4. Demo notebook

Open `notebooks/demo_inference.ipynb` - it loads `Sentinel2Matcher` from `src/inference.py` and
visualizes matches on both real cross-season pairs and synthetic ground-truth pairs, with green
lines for RANSAC inliers and red lines for rejected outliers.

## Baseline results

Evaluated on all 120 synthetic ground-truth pairs (`src/evaluate.py`, pretrained LoFTR
`outdoor`, confidence threshold 0.6, **before** RANSAC filtering):

| Metric | Value |
|---|---|
| Evaluated pairs | 120 |
| Mean matches per pair | 1408.05 |
| Mean reprojection error (px) | 43.03 |

## Possible improvements

See the improvement ideas report (`reports/Sentinel2_Matching_Report.pdf`) for the full report
on limitations and ideas to improve the solution further.
