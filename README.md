# Multi-Sensor Trajectory Fusion and Behavioral Modeling for Pedestrian Safety

This project develops a multi-sensor framework for automated pedestrian safety assessment at unsignalized midblock crosswalks. It integrates Bosch RGB and FLIR thermal camera data, computer vision, trajectory fusion, surrogate safety analysis, and discrete choice modeling to examine pedestrian–vehicle interactions at two study sites in Maryland.

## Trajectory Fusion Results

<p align="center">
  <img src="assets/figure-24.webp" alt="Bosch RGB, FLIR thermal, and Kalman-fused road-user trajectories in bird's-eye view and cumulative distance over time" width="900">
</p>

*Example of cross-sensor trajectory fusion: spatial trajectories (left) and cumulative distance over time (right) from Bosch RGB, FLIR thermal, and Kalman-fused observations.*

## Methodology

The framework transforms video observations into event-level data for behavioral and safety analysis, with cross-camera trajectory matching, human verification, and sensor-fusion validation.

<p align="center">
  <img src="assets/figure-13.webp" alt="Four-stage multi-sensor framework from RGB and thermal videos to trajectory fusion, interaction extraction, and behavioral modeling" width="800">
</p>

*Research framework: detection and spatial transformation, cross-sensor trajectory fusion, interaction extraction, and metric generation and modeling.*

## Technologies and Methods

| Area | Tools and methods |
| --- | --- |
| Programming and data analysis | Python, pandas, NumPy, SciPy |
| Computer vision | YOLO, ByteTrack, vehicle and pedestrian tracking |
| Spatial analysis | Homography, bird's-eye-view projection, trajectory kinematics |
| Multi-sensor fusion | Cross-camera trajectory matching, Kalman filtering |
| Safety analysis | Pedestrian–vehicle interaction extraction, surrogate safety measures |
| Statistical modeling | Discrete choice models, likelihood-ratio tests, random coefficients, Gauss–Hermite quadrature |

## Repository Structure

```text
.
├── assets/                 # Research figures
├── config/                 # Model settings and homography matrices
├── data/
│   ├── processed/          # Two-site modeling dataset
│   └── derived/            # Heterogeneity-analysis cohort
├── docs/                   # Pipeline and variable documentation
├── outputs/                # Model results and fusion validation
├── src/                    # Analysis pipeline
└── tests/                  # Data and repository integrity checks
```

## Quick Start

Python 3.10 or newer is recommended. From the repository root, create an environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The included modeling datasets allow the final behavioral and heterogeneity analyses to be reproduced without raw videos:

```bash
python -m src.modeling.fit_final_behavioral_models
python -m src.modeling.screen_beta_heterogeneity
```

Run the integrity checks:

```bash
python -m pip install pytest
pytest -q
```

## Selected Results

- The final event-level dataset contains 37 variables. The independent-yielding analysis includes 453 observations: 261 from Site 1 and 192 from Site 2.
- At Site 2, higher vehicle approach speed was associated with a lower likelihood of driver yielding.
- The joint relative-scale Model 3m fit significantly better than the more restricted Model 4 (likelihood-ratio test: p = 0.000125).
- None of the eight prespecified random-coefficient candidates showed statistical support at the 5% level; the screening decisions were stable at 300 quadrature nodes.
- Fusion validation evaluates internal consistency between the two sensors rather than absolute positional accuracy.

For an additional view of the safety analysis, see the [empirical and fitted surrogate safety measure distributions](assets/figure-18.webp), comparing spatial gap, temporal gap, RTTC, and PET across both study sites.

## Documentation

- [Detailed analysis pipeline](docs/PIPELINE.md)
- [Modeling data dictionary](docs/DATA_DICTIONARY.md)
- [Data requirements](data/README.md)
- [Sensor fusion validation report](outputs/fusion_validation/VALIDATION_REPORT.md)

## Data Availability

Raw videos, camera and BEV images, model weights, and large intermediate outputs are not included. Reproducing the full video-to-model pipeline requires the original input data and the configuration described in the documentation. Data sharing is subject to applicable study permissions. Confirm data-use and IRB requirements before public release.

## Citation and License

The associated manuscript citation and license can be added once finalized. No license is currently asserted.

## Author

**Faeze Momeni Rad**  
Ph.D. Candidate in Transportation Engineering  
University of Maryland, College Park

<<<<<<< HEAD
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
=======
[Email](mailto:faeze@umd.edu) · [Google Scholar](https://scholar.google.com/citations?user=-eB0y_AAAAAJ&hl=en) · [GitHub](https://github.com/FaezeMnr) · [LinkedIn](https://www.linkedin.com/in/faeze-rad-b544a6190/)
>>>>>>> 4121c85 (Update README with research figures and results)
