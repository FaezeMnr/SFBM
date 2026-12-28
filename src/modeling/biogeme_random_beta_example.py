#!/usr/bin/env python3
"""Clean Biogeme example for the final-model heterogeneity analysis.

The default example estimates the strongest candidate from the completed
screen: the mean-vehicle-speed coefficient at Site 2. Change SITE and
RANDOM_COLUMN below to demonstrate another site or coefficient.

This file is deliberately explicit for methodological review. The production
eight-model screen uses deterministic Gauss-Hermite integration in
``run_final_model_heterogeneity.py`` because variance components at zero can be
numerically difficult for a simulated-likelihood optimizer.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
from biogeme import models
from biogeme.expressions import Beta, Draws, Variable, exp
from biogeme.loglikelihood import mixedloglikelihood
from biogeme.results_processing import get_pandas_estimated_parameters
import numpy as np
import pandas as pd
from scipy.stats import chi2
from src.paths import OUTPUT_ROOT, PROCESSED_DATA_ROOT


# ---------------------------------------------------------------------------
# 1. Analysis settings
# ---------------------------------------------------------------------------

SITE = 2
RANDOM_COLUMN = "Veh_Mean_Speed_fps_z"
NUMBER_OF_DRAWS = 10_000
SEED = 20261206

HERE = Path(__file__).resolve().parent
SOURCE = PROCESSED_DATA_ROOT / "modeling_dataset.csv"
OUTPUTS = OUTPUT_ROOT / "heterogeneity" / "biogeme_professor_example"

PREDICTORS = [
    "Dummy_Midday",
    "Opposing_Traffic_Presence",
    "Dummy_Heavy_Vehicle",
    "Veh_Mean_Speed_fps_z",
]


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


# ---------------------------------------------------------------------------
# 2. Reconstruct the exact final-model cohort
# ---------------------------------------------------------------------------

def zscore(series: pd.Series) -> pd.Series:
    """Match the pooled standardization used in the previous-paper model."""
    numeric = pd.to_numeric(series, errors="coerce")
    return (numeric - numeric.mean()) / numeric.std()


def load_site_data(site: int) -> pd.DataFrame:
    data = pd.read_csv(SOURCE, low_memory=False)
    data["Site_2"] = (data["Site_ID"].astype(str) == "Site 2").astype(int)
    data["Veh_Mean_Speed_fps_z"] = zscore(data["Veh_Mean_Speed_fps"])
    data = data.dropna(
        subset=["Veh_Did_Yield_To_Ped", "Site_2", *PREDICTORS]
    ).copy()
    data["Y_BIN"] = data["Veh_Did_Yield_To_Ped"].astype(int) + 1
    site_data = data.loc[data["Site_2"].eq(site - 1)].copy()
    expected = {1: 261, 2: 192}[site]
    if len(site_data) != expected:
        raise ValueError(f"Expected Site {site} N={expected}; found {len(site_data)}")
    return site_data


# ---------------------------------------------------------------------------
# 3. Declare Biogeme variables and fixed mean coefficients
# ---------------------------------------------------------------------------

Y = Variable("Y_BIN")
X_MIDDAY = Variable("Dummy_Midday")
X_OPPOSING = Variable("Opposing_Traffic_Presence")
X_HEAVY = Variable("Dummy_Heavy_Vehicle")
X_SPEED = Variable("Veh_Mean_Speed_fps_z")

ASC_YIELD = Beta("ASC_YIELD", 0.0, None, None, 0)
B_MIDDAY = Beta("B_Dummy_Midday", 0.0, None, None, 0)
B_OPPOSING = Beta("B_Opposing_Traffic_Presence", 0.0, None, None, 0)
B_HEAVY = Beta("B_Dummy_Heavy_Vehicle", 0.0, None, None, 0)
B_SPEED = Beta("B_Veh_Mean_Speed_fps_z", 0.0, None, None, 0)

MEAN_BETAS = {
    "Dummy_Midday": B_MIDDAY,
    "Opposing_Traffic_Presence": B_OPPOSING,
    "Dummy_Heavy_Vehicle": B_HEAVY,
    "Veh_Mean_Speed_fps_z": B_SPEED,
}

X_VARIABLES = {
    "Dummy_Midday": X_MIDDAY,
    "Opposing_Traffic_Presence": X_OPPOSING,
    "Dummy_Heavy_Vehicle": X_HEAVY,
    "Veh_Mean_Speed_fps_z": X_SPEED,
}


# ---------------------------------------------------------------------------
# 4. Fixed binary-logit model from the previous paper
# ---------------------------------------------------------------------------

def fixed_utility():
    return (
        ASC_YIELD
        + B_MIDDAY * X_MIDDAY
        + B_OPPOSING * X_OPPOSING
        + B_HEAVY * X_HEAVY
        + B_SPEED * X_SPEED
    )


def fixed_log_likelihood():
    utilities = {1: 0, 2: fixed_utility()}
    availability = {1: 1, 2: 1}
    return models.loglogit(utilities, availability, Y)


# ---------------------------------------------------------------------------
# 5. Normal random coefficient
#
#    beta_n = mean_beta + sigma_beta * Normal(0, 1)
#
# sigma is constrained to be nonnegative. The null hypothesis of no
# heterogeneity is sigma = 0.
# ---------------------------------------------------------------------------

SD_RANDOM_BETA = Beta(
    f"SD_{RANDOM_COLUMN}",
    0.10,   # starting value
    0.0,    # lower bound: standard deviations cannot be negative
    20.0,   # numerical upper bound
    0,
)

NORMAL_DRAW = Draws("NORMAL_RANDOM_BETA", "NORMAL_MLHS_ANTI")

RANDOM_BETA = MEAN_BETAS[RANDOM_COLUMN] + SD_RANDOM_BETA * NORMAL_DRAW


def random_utility():
    utility = ASC_YIELD
    for column in PREDICTORS:
        beta = RANDOM_BETA if column == RANDOM_COLUMN else MEAN_BETAS[column]
        utility += beta * X_VARIABLES[column]
    return utility


def random_log_likelihood():
    utilities = {1: 0, 2: random_utility()}
    availability = {1: 1, 2: 1}

    # Conditional probability for each random draw.
    conditional_probability = exp(
        models.loglogit(utilities, availability, Y)
    )

    # Integrate the conditional probability over the normal beta distribution.
    return mixedloglikelihood(conditional_probability)


# ---------------------------------------------------------------------------
# 6. Estimate the fixed model, then the random-coefficient model
# ---------------------------------------------------------------------------

def parameter_table(results) -> pd.DataFrame:
    table = get_pandas_estimated_parameters(estimation_results=results).copy()
    if "Name" not in table.columns:
        table = table.reset_index().rename(
            columns={table.index.name or "index": "Name"}
        )
    return table


def estimate_fixed(database: db.Database):
    estimator = bio.BIOGEME(
        database,
        fixed_log_likelihood(),
        generate_html=False,
        generate_yaml=False,
        save_iterations=False,
        optimization_algorithm="simple_bounds",
        max_iterations=5_000,
    )
    estimator.model_name = f"Professor_Fixed_Site{SITE}"
    return estimator.estimate(recycle=False)


def estimate_random(database: db.Database, fixed_parameters: pd.DataFrame):
    starts = {
        str(row["Name"]): float(row["Value"])
        for _, row in fixed_parameters.iterrows()
    }
    starts[f"SD_{RANDOM_COLUMN}"] = 0.10

    estimator = bio.BIOGEME(
        database,
        random_log_likelihood(),
        number_of_draws=NUMBER_OF_DRAWS,
        seed=SEED,
        generate_html=False,
        generate_yaml=False,
        save_iterations=False,
        optimization_algorithm="simple_bounds",
        max_iterations=5_000,
    )
    estimator.model_name = f"Professor_Random_{RANDOM_COLUMN}_Site{SITE}"
    return estimator.estimate(starting_values=starts, recycle=False)


def main():
    if SITE not in (1, 2):
        raise ValueError("SITE must be 1 or 2")
    if RANDOM_COLUMN not in PREDICTORS:
        raise ValueError(f"RANDOM_COLUMN must be one of {PREDICTORS}")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    site_data = load_site_data(SITE)
    numeric_data = site_data.select_dtypes(include=["number"]).copy()
    database = db.Database(f"Final_Site{SITE}", numeric_data)

    # Keeping Biogeme's configuration and temporary files inside the isolated
    # research output directory prevents changes to the previous-paper folders.
    with working_directory(OUTPUTS):
        fixed_results = estimate_fixed(database)
        fixed_parameters = parameter_table(fixed_results)
        random_results = estimate_random(database, fixed_parameters)

    fixed_parameters.to_csv(OUTPUTS / "fixed_parameters.csv", index=False)
    random_parameters = parameter_table(random_results)
    random_parameters.to_csv(OUTPUTS / "random_parameters.csv", index=False)

    fixed_ll = float(fixed_results.final_loglikelihood)
    random_ll = float(random_results.final_loglikelihood)
    likelihood_ratio = max(0.0, 2.0 * (random_ll - fixed_ll))
    boundary_p = (
        0.5 * float(chi2.sf(likelihood_ratio, 1))
        if likelihood_ratio > 0
        else 1.0
    )

    summary = pd.DataFrame(
        [
            {
                "site": SITE,
                "random_coefficient": RANDOM_COLUMN,
                "N": len(site_data),
                "draws": NUMBER_OF_DRAWS,
                "fixed_log_likelihood": fixed_ll,
                "random_log_likelihood": random_ll,
                "likelihood_ratio": likelihood_ratio,
                "boundary_adjusted_LR_p": boundary_p,
                "fixed_AIC": float(fixed_results.akaike_information_criterion),
                "random_AIC": float(random_results.akaike_information_criterion),
                "fixed_converged": bool(getattr(fixed_results, "convergence", True)),
                "random_converged": bool(getattr(random_results, "convergence", True)),
            }
        ]
    )
    summary.to_csv(OUTPUTS / "model_comparison.csv", index=False)

    print("\nFixed parameters")
    print(fixed_parameters.to_string(index=False))
    print("\nRandom-coefficient parameters")
    print(random_parameters.to_string(index=False))
    print(
        "\nInference note: use boundary_adjusted_LR_p for the heterogeneity "
        "test; the ordinary Wald p-value for SD is secondary."
    )
    print("\nModel comparison")
    print(summary.to_string(index=False))
    print(f"\nOutputs: {OUTPUTS}")


if __name__ == "__main__":
    main()
