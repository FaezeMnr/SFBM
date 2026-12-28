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
