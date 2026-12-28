# Configuration

The four frozen homography matrices used in the study are in `calibration/`.
The source/destination calibration points remain in the corresponding scripts
under `src/calibration/`, making each matrix reproducible.

`heterogeneity_spec.json` freezes the sample sizes, predictors, quadrature
settings, optimizer starts, and inferential procedure used by the final
random-parameter screen.

Machine-specific locations are not stored here. Set the environment variables
shown in `.env.example` when data are outside the default `data/` tree.
