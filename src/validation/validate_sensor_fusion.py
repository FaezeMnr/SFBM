#!/usr/bin/env python3
"""Quantitative, non-destructive validation of the Bosch-FLIR fusion pipeline.

The script distinguishes internal consistency from absolute accuracy. It uses:
1. held-out reprojection of the manually selected homography correspondences;
2. frame-level Bosch-FLIR agreement on accepted, matched trajectories;
3. temporal coverage/complementarity of the two sensors and fused output;
4. kinematic smoothness of raw and fused trajectories; and
5. descriptive counts from the final matching reports.

It does not modify the fusion outputs or the manuscript.
"""

from __future__ import annotations

import math
import re
import runpy
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.paths import INTERIM_DATA_ROOT, OUTPUT_ROOT, REPO_ROOT


ROOT = REPO_ROOT
FUSION_DIR = INTERIM_DATA_ROOT / "fusion"
MATCH_DIR = INTERIM_DATA_ROOT / "matching"
HOMOGRAPHY_DIR = ROOT / "src" / "calibration"
OUTPUT_DIR = OUTPUT_ROOT / "fusion_validation"
FIGURE_DIR = OUTPUT_DIR / "figures"

M_TO_FT = 3.28084
MPP = 0.075
RNG_SEED = 20261103

SITES = {
    "Site 1": {
        "accepted_dir": FUSION_DIR / "site1",
        "match_report": MATCH_DIR / "site1" / "Sensor_Match_Final_Report.csv",
    },
    "Site 2": {
        "accepted_dir": FUSION_DIR / "site2",
        "match_report": MATCH_DIR / "site2" / "Sensor_Match_Final_Report.csv",
    },
}

HOMOGRAPHY_SCRIPTS = {
    "Site 1 Bosch": HOMOGRAPHY_DIR / "calibrate_site1_bosch.py",
    "Site 1 FLIR": HOMOGRAPHY_DIR / "calibrate_site1_flir.py",
    "Site 2 Bosch": HOMOGRAPHY_DIR / "calibrate_site2_bosch.py",
    "Site 2 FLIR": HOMOGRAPHY_DIR / "calibrate_site2_flir.py",
}

POSITION_COLS = [
    "Time_abs",
    "BEV_X_B",
    "BEV_Y_B",
    "BEV_X_F",
    "BEV_Y_F",
    "Fused_X",
    "Fused_Y",
    "Type_B",
    "Type_F",
]


def object_type(filename: str, df: pd.DataFrame) -> str:
    match = re.search(
        r"_(Car|Van|Truck|Bus|Motorcycle|Pedestrian|Person|Unknown)_Fused",
        filename,
        flags=re.IGNORECASE,
    )
    if match:
        value = match.group(1).lower()
    else:
        values: list[str] = []
        for col in ("Type_B", "Type_F"):
            if col in df:
                values.extend(df[col].dropna().astype(str).str.lower().tolist())
        value = pd.Series(values).mode().iloc[0] if values else "unknown"
    if value in {"pedestrian", "person"}:
        return "Pedestrian"
    if value in {"car", "van", "truck", "bus", "motorcycle"}:
        return "Vehicle"
    return "Unknown"


def safe_quantile(values: np.ndarray, q: float) -> float:
    return float(np.nanquantile(values, q)) if len(values) else np.nan


def summarize_error(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {
            "n_paired_frames": 0,
            "mean_error_ft": np.nan,
            "median_error_ft": np.nan,
            "rmse_ft": np.nan,
            "p90_error_ft": np.nan,
            "p95_error_ft": np.nan,
            "pct_within_1ft": np.nan,
            "pct_within_2ft": np.nan,
            "pct_within_3ft": np.nan,
            "pct_within_5ft": np.nan,
            "pct_within_10ft": np.nan,
        }
    return {
        "n_paired_frames": int(len(values)),
        "mean_error_ft": float(np.mean(values)),
        "median_error_ft": float(np.median(values)),
        "rmse_ft": float(np.sqrt(np.mean(values**2))),
        "p90_error_ft": safe_quantile(values, 0.90),
        "p95_error_ft": safe_quantile(values, 0.95),
        "pct_within_1ft": float(np.mean(values <= 1.0) * 100),
        "pct_within_2ft": float(np.mean(values <= 2.0) * 100),
        "pct_within_3ft": float(np.mean(values <= 3.0) * 100),
        "pct_within_5ft": float(np.mean(values <= 5.0) * 100),
        "pct_within_10ft": float(np.mean(values <= 10.0) * 100),
    }


def bootstrap_trajectory_mean_ci(
    trajectory_means: np.ndarray, n_boot: int = 2000
) -> tuple[float, float]:
    values = np.asarray(trajectory_means, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(RNG_SEED)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = samples.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def acceleration_magnitudes(
    time: pd.Series, x: pd.Series, y: pd.Series
) -> np.ndarray:
    """Acceleration magnitudes using only adjacent, near-frame-rate samples.

    Limiting intervals to 0.015--0.10 s prevents long detection gaps from being
    treated as continuous high-frequency observations.
    """
    d = pd.DataFrame({"t": time, "x": x, "y": y}).apply(
        pd.to_numeric, errors="coerce"
    )
    d = d.dropna().sort_values("t").drop_duplicates("t")
    if len(d) < 3:
        return np.array([], dtype=float)
    t = d["t"].to_numpy(float)
    xy = d[["x", "y"]].to_numpy(float) * M_TO_FT
    dt = np.diff(t)
    valid_step = (dt >= 0.015) & (dt <= 0.10)
    velocity = np.diff(xy, axis=0) / dt[:, None]
    dt_acc = (dt[:-1] + dt[1:]) / 2.0
    valid_acc = valid_step[:-1] & valid_step[1:] & (dt_acc > 0)
    if not valid_acc.any():
        return np.array([], dtype=float)
    acceleration = np.diff(velocity, axis=0) / dt_acc[:, None]
    magnitudes = np.linalg.norm(acceleration, axis=1)
    return magnitudes[valid_acc & np.isfinite(magnitudes)]


def analyze_accepted_trajectories() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trajectory_rows: list[dict] = []
    paired_frame_parts: list[pd.DataFrame] = []
    acceleration_parts: list[pd.DataFrame] = []

    for site, config in SITES.items():
        files = sorted(config["accepted_dir"].rglob("Data_*_Fused.csv"))
        print(f"Reading {len(files):,} accepted trajectories for {site}...")
        for index, path in enumerate(files, start=1):
            header = pd.read_csv(path, nrows=0).columns
            usecols = [col for col in POSITION_COLS if col in header]
            df = pd.read_csv(path, usecols=usecols, low_memory=False)
            for col in POSITION_COLS:
                if col not in df:
                    df[col] = np.nan
            numeric = [
                "Time_abs",
                "BEV_X_B",
                "BEV_Y_B",
                "BEV_X_F",
                "BEV_Y_F",
                "Fused_X",
                "Fused_Y",
            ]
            df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
            kind = object_type(path.name, df)

            b = df[["BEV_X_B", "BEV_Y_B"]].notna().all(axis=1)
            f = df[["BEV_X_F", "BEV_Y_F"]].notna().all(axis=1)
            fused = df[["Fused_X", "Fused_Y"]].notna().all(axis=1)
            both = b & f
            union = b | f
            n_b, n_f = int(b.sum()), int(f.sum())
            n_both, n_union, n_fused = int(both.sum()), int(union.sum()), int(fused.sum())

            if n_both:
                dx = (df.loc[both, "BEV_X_B"] - df.loc[both, "BEV_X_F"]) * M_TO_FT
                dy = (df.loc[both, "BEV_Y_B"] - df.loc[both, "BEV_Y_F"]) * M_TO_FT
                err = np.hypot(dx, dy)
                frame_part = pd.DataFrame(
                    {
                        "site": site,
                        "object_class": kind,
                        "trajectory": path.name,
                        "dx_bosch_minus_flir_ft": dx.to_numpy(),
                        "dy_bosch_minus_flir_ft": dy.to_numpy(),
                        "distance_error_ft": err.to_numpy(),
                    }
                )
                paired_frame_parts.append(frame_part)
                mean_err = float(err.mean())
                median_err = float(err.median())
                rmse = float(np.sqrt(np.mean(err.to_numpy() ** 2)))
                p95 = float(err.quantile(0.95))
                bias_x = float(dx.mean())
                bias_y = float(dy.mean())
            else:
                mean_err = median_err = rmse = p95 = bias_x = bias_y = np.nan

            trajectory_rows.append(
                {
                    "site": site,
                    "object_class": kind,
                    "trajectory": path.name,
                    "rows": len(df),
                    "bosch_frames": n_b,
                    "flir_frames": n_f,
                    "paired_frames": n_both,
                    "sensor_union_frames": n_union,
                    "fused_frames": n_fused,
                    "paired_fraction_of_union": n_both / n_union if n_union else np.nan,
                    "complementary_fraction_of_union": (n_union - n_both) / n_union
                    if n_union
                    else np.nan,
                    "fusion_gain_vs_best_sensor_pct":
                    100 * (n_fused - max(n_b, n_f)) / max(n_b, n_f)
                    if max(n_b, n_f)
                    else np.nan,
                    "mean_pair_error_ft": mean_err,
                    "median_pair_error_ft": median_err,
                    "rmse_pair_error_ft": rmse,
                    "p95_pair_error_ft": p95,
                    "mean_dx_bosch_minus_flir_ft": bias_x,
                    "mean_dy_bosch_minus_flir_ft": bias_y,
                }
            )

            for source, xcol, ycol in (
                ("Bosch", "BEV_X_B", "BEV_Y_B"),
                ("FLIR", "BEV_X_F", "BEV_Y_F"),
                ("Fused", "Fused_X", "Fused_Y"),
            ):
                values = acceleration_magnitudes(
                    df["Time_abs"], df[xcol], df[ycol]
                )
                if len(values):
                    acceleration_parts.append(
                        pd.DataFrame(
                            {
                                "site": site,
                                "object_class": kind,
                                "trajectory": path.name,
                                "source": source,
                                "acceleration_magnitude_ft_s2": values,
                            }
                        )
                    )

            if index % 1000 == 0:
                print(f"  processed {index:,}/{len(files):,}")

    trajectories = pd.DataFrame(trajectory_rows)
    paired_frames = (
        pd.concat(paired_frame_parts, ignore_index=True)
        if paired_frame_parts
        else pd.DataFrame()
    )
    accelerations = (
        pd.concat(acceleration_parts, ignore_index=True)
        if acceleration_parts
        else pd.DataFrame()
    )
    return trajectories, paired_frames, accelerations


def agreement_summary(
    trajectories: pd.DataFrame, paired_frames: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict] = []
    grouping_specs = [(["site"], "All classes"), (["site", "object_class"], None)]
    for group_cols, class_label in grouping_specs:
        grouped = paired_frames.groupby(group_cols, dropna=False)
        for keys, frame_group in grouped:
            keys = keys if isinstance(keys, tuple) else (keys,)
            labels = dict(zip(group_cols, keys))
            site = labels["site"]
            kind = class_label or labels["object_class"]
            tr = trajectories[trajectories["site"].eq(site)]
            if class_label is None:
                tr = tr[tr["object_class"].eq(kind)]
            metrics = summarize_error(frame_group["distance_error_ft"].to_numpy())
            traj_means = tr["mean_pair_error_ft"].dropna().to_numpy()
            ci_low, ci_high = bootstrap_trajectory_mean_ci(traj_means)
            rows.append(
                {
                    "site": site,
                    "object_class": kind,
                    "n_trajectories": int(tr["mean_pair_error_ft"].notna().sum()),
                    **metrics,
                    "mean_dx_bosch_minus_flir_ft": float(
                        frame_group["dx_bosch_minus_flir_ft"].mean()
                    ),
                    "mean_dy_bosch_minus_flir_ft": float(
                        frame_group["dy_bosch_minus_flir_ft"].mean()
                    ),
                    "trajectory_cluster_mean_error_ft": float(np.mean(traj_means)),
                    "trajectory_cluster_mean_95ci_low_ft": ci_low,
                    "trajectory_cluster_mean_95ci_high_ft": ci_high,
                }
            )
    return pd.DataFrame(rows)


def coverage_summary(trajectories: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (site, kind), group in trajectories.groupby(["site", "object_class"]):
        union = group["sensor_union_frames"].sum()
        rows.append(
            {
                "site": site,
                "object_class": kind,
                "n_trajectories": len(group),
                "bosch_frames": int(group["bosch_frames"].sum()),
                "flir_frames": int(group["flir_frames"].sum()),
                "paired_frames": int(group["paired_frames"].sum()),
                "sensor_union_frames": int(union),
                "fused_frames": int(group["fused_frames"].sum()),
                "paired_fraction_of_union_pct":
                float(100 * group["paired_frames"].sum() / union) if union else np.nan,
                "complementary_fraction_of_union_pct":
                float(100 * (union - group["paired_frames"].sum()) / union)
                if union
                else np.nan,
                "median_trajectory_fusion_gain_vs_best_sensor_pct": float(
                    group["fusion_gain_vs_best_sensor_pct"].median()
                ),
                "p25_trajectory_fusion_gain_pct": float(
                    group["fusion_gain_vs_best_sensor_pct"].quantile(0.25)
                ),
                "p75_trajectory_fusion_gain_pct": float(
                    group["fusion_gain_vs_best_sensor_pct"].quantile(0.75)
                ),
            }
        )
    return pd.DataFrame(rows)


def smoothness_summary(accelerations: pd.DataFrame) -> pd.DataFrame:
    if accelerations.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for (site, kind, source), group in accelerations.groupby(
        ["site", "object_class", "source"]
    ):
        values = group["acceleration_magnitude_ft_s2"].to_numpy()
        trajectory_medians = group.groupby("trajectory")[
            "acceleration_magnitude_ft_s2"
        ].median()
        rows.append(
            {
                "site": site,
                "object_class": kind,
                "source": source,
                "n_trajectories": trajectory_medians.size,
                "n_acceleration_samples": len(values),
                "median_acceleration_ft_s2": float(np.median(values)),
                "p90_acceleration_ft_s2": safe_quantile(values, 0.90),
                "p95_acceleration_ft_s2": safe_quantile(values, 0.95),
                "median_of_trajectory_medians_ft_s2": float(
                    trajectory_medians.median()
                ),
            }
        )
    return pd.DataFrame(rows)


def project_points(src: np.ndarray, homography: np.ndarray) -> np.ndarray:
    src_h = np.column_stack([src.astype(float), np.ones(len(src))])
    projected_h = (homography @ src_h.T).T
    return projected_h[:, :2] / projected_h[:, 2, None]


def homography_validation() -> pd.DataFrame:
    rows: list[dict] = []
    for label, script in HOMOGRAPHY_SCRIPTS.items():
        namespace = runpy.run_path(str(script))
        src = np.asarray(namespace["src_pts"], dtype=float)
        dst = np.asarray(namespace["dst_pts"], dtype=float)
        h_full, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        residual_px = np.linalg.norm(project_points(src, h_full) - dst, axis=1)

        loo_px: list[float] = []
        for held_out in range(len(src)):
            keep = np.ones(len(src), dtype=bool)
            keep[held_out] = False
            h_loo, _ = cv2.findHomography(src[keep], dst[keep], cv2.RANSAC, 5.0)
            if h_loo is None:
                loo_px.append(np.nan)
                continue
            prediction = project_points(src[[held_out]], h_loo)[0]
            loo_px.append(float(np.linalg.norm(prediction - dst[held_out])))

        residual_ft = residual_px * MPP * M_TO_FT
        loo_ft = np.asarray(loo_px) * MPP * M_TO_FT
        rows.append(
            {
                "calibration": label,
                "n_control_points": len(src),
                "ransac_inliers": int(mask.sum()) if mask is not None else np.nan,
                "in_sample_mean_error_ft": float(np.nanmean(residual_ft)),
                "in_sample_rmse_ft": float(np.sqrt(np.nanmean(residual_ft**2))),
                "in_sample_p95_error_ft": safe_quantile(residual_ft, 0.95),
                "leave_one_out_median_error_ft": float(np.nanmedian(loo_ft)),
                "leave_one_out_mean_error_ft": float(np.nanmean(loo_ft)),
                "leave_one_out_rmse_ft": float(np.sqrt(np.nanmean(loo_ft**2))),
                "leave_one_out_p95_error_ft": safe_quantile(loo_ft, 0.95),
                "leave_one_out_max_error_ft": float(np.nanmax(loo_ft)),
            }
        )
    return pd.DataFrame(rows)


def matching_summary() -> pd.DataFrame:
    rows: list[dict] = []
    for site, config in SITES.items():
        report = pd.read_csv(config["match_report"], low_memory=False)
        bosch = report["Bosch_IDs"].fillna("").astype(str).str.strip()
        flir = report["FLIR_IDs"].fillna("").astype(str).str.strip()
        b_present = ~bosch.str.lower().isin({"", "nan", "no match", "none"})
        f_present = ~flir.str.lower().isin({"", "nan", "no match", "none"})
        status = np.select(
            [b_present & f_present, b_present & ~f_present, ~b_present & f_present],
            ["Matched pair", "Bosch only", "FLIR only"],
            default="Neither/unclear",
        )
        work = report.assign(status=status)
        work["object_class"] = np.where(
            work["Type"].astype(str).str.lower().isin({"pedestrian", "person"}),
            "Pedestrian",
            "Vehicle",
        )
        for kind, group in work.groupby("object_class"):
            counts = group["status"].value_counts()
            numeric_error = pd.to_numeric(group["Error_ft"], errors="coerce")
            rows.append(
                {
                    "site": site,
                    "object_class": kind,
                    "report_records": len(group),
                    "matched_pair_records": int(counts.get("Matched pair", 0)),
                    "bosch_only_records": int(counts.get("Bosch only", 0)),
                    "flir_only_records": int(counts.get("FLIR only", 0)),
                    "unclear_records": int(counts.get("Neither/unclear", 0)),
                    "reported_match_error_median_ft": float(numeric_error.median()),
                    "reported_match_error_p95_ft": float(numeric_error.quantile(0.95)),
                }
            )
    return pd.DataFrame(rows)


def create_figures(
    paired_frames: pd.DataFrame,
    coverage: pd.DataFrame,
    smoothness: pd.DataFrame,
) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for site, group in paired_frames.groupby("site"):
        values = np.sort(group["distance_error_ft"].dropna().to_numpy())
        y = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, y, linewidth=1.7, label=site)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Bosch-FLIR positional disagreement (ft)")
    ax.set_ylabel("Empirical cumulative probability")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "sensor_agreement_ecdf.png", dpi=300)
    plt.close(fig)

    plot_data = coverage.copy()
    labels = plot_data["site"] + "\n" + plot_data["object_class"]
    x = np.arange(len(plot_data))
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.bar(
        x,
        plot_data["median_trajectory_fusion_gain_vs_best_sensor_pct"],
        color="#4c78a8",
    )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Median coverage gain vs. best single sensor (%)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fusion_coverage_gain.png", dpi=300)
    plt.close(fig)

    if not smoothness.empty:
        pivot = smoothness.pivot_table(
            index=["site", "object_class"],
            columns="source",
            values="median_of_trajectory_medians_ft_s2",
        ).reset_index()
        labels = pivot["site"] + "\n" + pivot["object_class"]
        x = np.arange(len(pivot))
        width = 0.25
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for offset, source in zip((-width, 0, width), ("Bosch", "FLIR", "Fused")):
            ax.bar(x + offset, pivot.get(source, np.nan), width, label=source)
        ax.set_xticks(x, labels)
        ax.set_ylabel("Median trajectory acceleration magnitude (ft/s²)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "trajectory_smoothness.png", dpi=300)
        plt.close(fig)


def fmt(value: float, digits: int = 2) -> str:
    return "NA" if pd.isna(value) else f"{value:.{digits}f}"


def write_report(
    agreement: pd.DataFrame,
    coverage: pd.DataFrame,
    smoothness: pd.DataFrame,
    homography: pd.DataFrame,
    matching: pd.DataFrame,
) -> None:
    lines = [
        "# Quantitative validation of Bosch-FLIR sensor fusion",
        "",
        "## Interpretation boundary",
        "",
        "The Bosch-FLIR comparison is an internal-consistency validation, not an "
        "absolute-accuracy test: neither camera is an independent ground-truth system. "
        "The homography assessment uses held-out reprojection of the manually selected "
        "calibration correspondences. A defensible absolute trajectory-accuracy claim "
        "would additionally require surveyed targets or blinded manual reference "
        "annotations not used to fit the homographies or select matches.",
        "",
        "## Main results",
        "",
    ]

    for site in ("Site 1", "Site 2"):
        row = agreement[
            agreement["site"].eq(site)
            & agreement["object_class"].eq("All classes")
        ].iloc[0]
        cov = coverage[coverage["site"].eq(site)]
        lines.extend(
            [
                f"- **{site}:** {int(row['n_trajectories']):,} accepted matched "
                f"trajectories contributed {int(row['n_paired_frames']):,} simultaneous "
                f"frames. Bosch-FLIR disagreement had median "
                f"{fmt(row['median_error_ft'])} ft, RMSE {fmt(row['rmse_ft'])} ft, and "
                f"95th percentile {fmt(row['p95_error_ft'])} ft. The trajectory-clustered "
                f"mean was {fmt(row['trajectory_cluster_mean_error_ft'])} ft "
                f"(bootstrap 95% CI {fmt(row['trajectory_cluster_mean_95ci_low_ft'])} to "
                f"{fmt(row['trajectory_cluster_mean_95ci_high_ft'])} ft).",
                f"  Across object classes, median per-trajectory coverage gain over the "
                f"better individual sensor ranged from "
                f"{fmt(cov['median_trajectory_fusion_gain_vs_best_sensor_pct'].min())}% "
                f"to {fmt(cov['median_trajectory_fusion_gain_vs_best_sensor_pct'].max())}%.",
            ]
        )

    lines.extend(
        [
            "",
            "## Homography held-out reprojection",
            "",
        ]
    )
    for _, row in homography.iterrows():
        lines.append(
            f"- **{row['calibration']}:** leave-one-out median "
            f"{fmt(row['leave_one_out_median_error_ft'])} ft, RMSE "
            f"{fmt(row['leave_one_out_rmse_ft'])} ft, 95th percentile "
            f"{fmt(row['leave_one_out_p95_error_ft'])} ft ({int(row['n_control_points'])} "
            "correspondences)."
        )

    lines.extend(
        [
            "",
            "## What can and cannot be claimed",
            "",
            "- The results quantify calibration reproducibility, cross-sensor agreement, "
            "temporal complementarity, and smoothing/continuity of the fused output.",
            "- Matching-report error is descriptive and selection-conditioned because "
            "spatial error was used when choosing matches. It must not be presented as "
            "an independent validation statistic.",
            "- Reduced acceleration variation demonstrates smoothing, not necessarily "
            "greater positional accuracy.",
            "- Precision, recall, and ID-switch error cannot be computed from the current "
            "verification videos alone because they contain no explicit human "
            "correct/incorrect labels.",
            "- For absolute validation, annotate a stratified random sample of frames or "
            "use surveyed ground-control targets, keeping those observations independent "
            "of calibration and matching.",
            "",
            "## Reproducibility",
            "",
            "All detailed values are in `sensor_fusion_validation.xlsx` and the companion "
            "CSV files. Metrics are based on the accepted dual-camera trajectories used "
            "for analysis; therefore, they characterize the retained analytic sample and "
            "should not be generalized to rejected or single-camera tracks.",
        ]
    )
    (OUTPUT_DIR / "VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trajectories, paired_frames, accelerations = analyze_accepted_trajectories()
    agreement = agreement_summary(trajectories, paired_frames)
    coverage = coverage_summary(trajectories)
    smoothness = smoothness_summary(accelerations)
    homography = homography_validation()
    matching = matching_summary()

    outputs = {
        "trajectory_metrics": trajectories,
        "sensor_agreement_summary": agreement,
        "coverage_summary": coverage,
        "smoothness_summary": smoothness,
        "homography_validation": homography,
        "matching_report_summary": matching,
    }
    for name, table in outputs.items():
        table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    with pd.ExcelWriter(
        OUTPUT_DIR / "sensor_fusion_validation.xlsx", engine="openpyxl"
    ) as writer:
        for name, table in outputs.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)

    create_figures(paired_frames, coverage, smoothness)
    write_report(agreement, coverage, smoothness, homography, matching)
    print(f"Validation outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
