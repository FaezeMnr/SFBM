# Quantitative validation of Bosch-FLIR sensor fusion

## Interpretation boundary

The Bosch-FLIR comparison is an internal-consistency validation, not an absolute-accuracy test: neither camera is an independent ground-truth system. The homography assessment uses held-out reprojection of the manually selected calibration correspondences. A defensible absolute trajectory-accuracy claim would additionally require surveyed targets or blinded manual reference annotations not used to fit the homographies or select matches.

## Main results

- **Site 1:** 2,251 accepted matched trajectories contributed 333,895 simultaneous frames. Bosch-FLIR disagreement had median 3.56 ft, RMSE 10.25 ft, and 95th percentile 19.16 ft. The trajectory-clustered mean was 8.81 ft (bootstrap 95% CI 8.36 to 9.30 ft).
  Across object classes, median per-trajectory coverage gain over the better individual sensor ranged from 0.85% to 3.52%.
- **Site 2:** 5,951 accepted matched trajectories contributed 338,888 simultaneous frames. Bosch-FLIR disagreement had median 5.06 ft, RMSE 14.75 ft, and 95th percentile 28.54 ft. The trajectory-clustered mean was 11.58 ft (bootstrap 95% CI 11.21 to 11.95 ft).
  Across object classes, median per-trajectory coverage gain over the better individual sensor ranged from 9.09% to 9.35%.

## Homography held-out reprojection

- **Site 1 Bosch:** leave-one-out median 0.51 ft, RMSE 8.19 ft, 95th percentile 14.52 ft (44 correspondences).
- **Site 1 FLIR:** leave-one-out median 0.54 ft, RMSE 5.58 ft, 95th percentile 9.22 ft (36 correspondences).
- **Site 2 Bosch:** leave-one-out median 1.88 ft, RMSE 3.56 ft, 95th percentile 6.58 ft (37 correspondences).
- **Site 2 FLIR:** leave-one-out median 1.26 ft, RMSE 4.42 ft, 95th percentile 12.15 ft (21 correspondences).

## What can and cannot be claimed

- The results quantify calibration reproducibility, cross-sensor agreement, temporal complementarity, and smoothing/continuity of the fused output.
- Matching-report error is descriptive and selection-conditioned because spatial error was used when choosing matches. It must not be presented as an independent validation statistic.
- Reduced acceleration variation demonstrates smoothing, not necessarily greater positional accuracy.
- Precision, recall, and ID-switch error cannot be computed from the current verification videos alone because they contain no explicit human correct/incorrect labels.
- For absolute validation, annotate a stratified random sample of frames or use surveyed ground-control targets, keeping those observations independent of calibration and matching.

## Reproducibility

All detailed values are in `sensor_fusion_validation.xlsx` and the companion CSV files. Metrics are based on the accepted dual-camera trajectories used for analysis; therefore, they characterize the retained analytic sample and should not be generalized to rejected or single-camera tracks.
