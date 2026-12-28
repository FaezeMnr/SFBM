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
├── data/                   # Modeling datasets (when available)
├── docs/                   # Pipeline and variable documentation
├── src/                    # Analysis pipeline
└── tests/                  # Data and repository integrity checks
```

## Installation

Python 3.10 or newer is recommended. From the repository root, create an environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Selected Results

- Analyzed 453 pedestrian–vehicle interactions in the independent
  yielding analysis across two unsignalized midblock crosswalks.
- Identified site-specific differences in pedestrian and driver behavior.
- Found a negative association between vehicle approach speed
  and driver yielding at Site 2.
- Evaluated cross-site behavioral differences through joint
  relative-scale discrete choice modeling.
- Assessed cross-sensor trajectory consistency using positional
  agreement, trajectory coverage, and smoothness.

## Documentation

- [Detailed analysis pipeline](docs/PIPELINE.md)
- [Modeling data dictionary](docs/DATA_DICTIONARY.md)
- [Data requirements](data/README.md)
