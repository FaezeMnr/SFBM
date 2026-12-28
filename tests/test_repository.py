from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_final_dataset_shape_and_sites():
    data = pd.read_csv(ROOT / "data" / "processed" / "modeling_dataset.csv")
    assert len(data) > 0
    assert len(data.columns) == 37
    assert set(data["Site_ID"].dropna()) == {"Site 1", "Site 2"}


def test_frozen_heterogeneity_cohort_sizes():
    cohort = pd.read_csv(
        ROOT / "data" / "derived" / "final_independent_yielding_cohort.csv"
    )
    assert cohort.groupby("Site_2").size().to_dict() == {0: 261, 1: 192}


def test_four_calibration_matrices_are_present():
    matrices = list((ROOT / "config" / "calibration").glob("*.npy"))
    assert len(matrices) == 4
