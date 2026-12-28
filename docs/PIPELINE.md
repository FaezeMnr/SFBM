# End-to-end workflow

| Stage | Input | Main operation | Output |
|---|---|---|---|
| 1. Tracking | Bosch/FLIR videos | YOLO 11 + ByteTrack; study-specific SSM point | Per-frame tracks |
| 2. Calibration | Camera/BEV control points | RANSAC homography | Four camera-to-BEV matrices |
| 3. Kinematics | Tracks + homography | Savitzky-Golay smoothing, BEV conversion, speed/acceleration | Kinematic tracks |
| 4. Matching | Synchronized Bosch/FLIR tracks | Time alignment, ROI filtering, spatial matching | Candidate matched trajectories and report |
| 5. Fusion | Accepted matches | Dynamic Kalman filtering and source-aware combination | Fused trajectories |
| 6. Interactions | Fused trajectories | Pedestrian platoons, path overlap, temporal interaction window | Interaction events |
| 7. Metrics | Interaction events | TTC, RTTC, PET, gaps, compliance, and behavioral variables | Per-event metric tables |
| 8. Dataset | Site 1/2 metrics | One record per unique event | Final modeling CSV |
| 9. Models | Final modeling CSV | Site-specific and joint discrete-choice models | Model estimates/tables |
| 10. Heterogeneity | Frozen yielding cohort | Fixed-model reproduction and one-at-a-time random-beta screen | Adjusted tests and parameter tables |
| 11. Validation | Accepted fused trajectories | Held-out reprojection, sensor agreement, coverage, smoothness | Validation report/workbook |

## Important study-specific decisions

- Bosch is sampled at 30 fps; FLIR uses 29.87821 fps.
- The BEV resolution is 0.075 meters per pixel.
- Camera matching thresholds and ROIs are site-specific and remain explicit in
  the scripts for auditability.
- Sensor agreement is an internal-consistency check, not independent ground
  truth. See `outputs/fusion_validation/VALIDATION_REPORT.md`.
- Site 1 has a four-alternative yield × crosswalk-use model; Site 2 has a
  two-alternative yielding model because crosswalk use is constant there.
- The final joint workflow uses standardized vehicle mean speed as the single
  cross-site scale anchor.
