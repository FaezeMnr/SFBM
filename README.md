# Multi-sensor trajectory fusion and behavioral modeling

This repository contains the final, curated workflow used to combine Bosch
visible-camera and FLIR thermal-camera trajectories at two pedestrian sites,
extract pedestrian–vehicle interactions and surrogate safety measures, and fit
site-specific and cross-site behavioral models.

The repository was rebuilt from the final working scripts in the research
workspace. Earlier experiments, duplicate versions, raw videos, neural-network
weights, and hundreds of gigabytes of regenerable outputs are intentionally not
included. The original workspace remains unchanged.

## Workflow

```mermaid
flowchart LR
    A[Videos] --> B[YOLO + ByteTrack]
    B --> C[Homography + kinematics]
    C --> D[Cross-camera matching]
    D --> E[Kalman sensor fusion]
    E --> F[Interaction extraction]
    F --> G[Safety and behavior metrics]
    G --> H[Two-site modeling dataset]
    H --> I[Behavioral choice models]
    I --> J[Beta heterogeneity screen]
    E --> K[Fusion validation]
```

See [the detailed pipeline](docs/PIPELINE.md) and
[modeling data dictionary](docs/DATA_DICTIONARY.md).

## Repository structure

```text
.
├── config/                 # Frozen model settings and homography matrices
├── data/
│   ├── processed/          # Final two-site modeling dataset
│   └── derived/            # Frozen heterogeneity-analysis cohort
├── docs/                   # Pipeline and variable documentation
├── outputs/
│   ├── behavioral_models/  # Final choice-model tables and summaries
│   ├── fusion_validation/  # Agreement, coverage, and smoothness validation
│   └── heterogeneity/      # Random-beta screening results
├── src/                    # Ordered analysis stages
└── tests/                  # Fast repository/data integrity checks
```

## Quick start: reproduce the final analyses

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The final modeling data are included, so the two principal analyses can be run
without the raw videos:

```bash
python -m src.modeling.fit_final_behavioral_models
python -m src.modeling.screen_beta_heterogeneity
```

The second command reproduces the independent fixed yielding models, evaluates
eight prespecified normal random-coefficient candidates with 200-node
Gauss–Hermite quadrature, applies boundary-adjusted likelihood-ratio tests and
Benjamini–Hochberg correction, and repeats the screen at 300 nodes.

Run the lightweight integrity checks with:

```bash
python -m pip install pytest
pytest -q
```

## Run the full video-to-model pipeline

Raw videos, camera/BEV images, and YOLO weights are not committed. Copy
`.env.example` to `.env` as a reference and export the relevant variables in
your shell. The expected data layout is documented in [data/README.md](data/README.md).

### 1. Detect and track objects

The tracking module is parameterized by site and sensor. Repeat it for each
available camera stream.

```bash
SFBM_SITE=site1 SFBM_SENSOR=bosch python -m src.tracking.track_videos
SFBM_SITE=site1 SFBM_SENSOR=flir  python -m src.tracking.track_videos
SFBM_SITE=site2 SFBM_SENSOR=bosch python -m src.tracking.track_videos
SFBM_SITE=site2 SFBM_SENSOR=flir  python -m src.tracking.track_videos
```

### 2. Recreate or audit the homographies

The committed matrices are the frozen matrices used in the study. Each script
also preserves its calibration correspondences and study ROI.

```bash
python -m src.calibration.calibrate_site1_bosch
python -m src.calibration.calibrate_site1_flir
python -m src.calibration.calibrate_site2_bosch
python -m src.calibration.calibrate_site2_flir
```

### 3. Add BEV kinematics

```bash
SFBM_SITE=site1 python -m src.kinematics.add_kinematics_bosch
SFBM_SITE=site1 python -m src.kinematics.add_kinematics_flir
SFBM_SITE=site2 python -m src.kinematics.add_kinematics_bosch
SFBM_SITE=site2 python -m src.kinematics.add_kinematics_flir
```

### 4. Match and review cross-camera trajectories

```bash
python -m src.matching.match_site1
python -m src.matching.match_site2
```

This stage generates candidate match reports, per-match CSVs, and verification
visuals. Human review is an explicit provenance step in the study: save the
accepted/stitched report as
`data/interim/matching/<site>/Stitched_Match_Report.csv` before fusion.

### 5. Fuse, extract events, and compute metrics

```bash
python -m src.fusion.fuse_site1
python -m src.fusion.fuse_site2
python -m src.interactions.extract_site1
python -m src.interactions.extract_site2
python -m src.metrics.calculate_site1
python -m src.metrics.calculate_site2
python -m src.dataset.build_modeling_dataset
```

### 6. Fit models and validate fusion

```bash
python -m src.modeling.fit_final_behavioral_models
python -m src.modeling.screen_beta_heterogeneity
python -m src.modeling.biogeme_random_beta_example
python -m src.validation.validate_sensor_fusion
```

## Included final results

- The final event dataset contains 37 variables across both sites.
- The frozen independent-yielding cohort contains 261 Site 1 and 192 Site 2
  observations.
- The final joint Model 3m used vehicle mean speed as the sole scale anchor and
  fit better than the more restricted Model 4 by LR = 29.342 (7 df,
  p = 0.000125).
- None of the eight prespecified random-beta screens was supported at the 5%
  level; all decisions were stable at 300 quadrature nodes.
- Fusion validation is intentionally described as internal cross-sensor
  consistency, not absolute positional accuracy. Full estimates and caveats are
  in [the validation report](outputs/fusion_validation/VALIDATION_REPORT.md).

## Data and privacy

Do not commit raw videos or other restricted data. The `.gitignore` excludes
videos, model weights, external data, and per-frame intermediates. Before making
the repository public, confirm that the included event-level dataset and result
files comply with the study's data-use and IRB requirements.

## Citation and license

Add the associated paper citation and choose a license before public release.
No license is asserted by this draft repository.
