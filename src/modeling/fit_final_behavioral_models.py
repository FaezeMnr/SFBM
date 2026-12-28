#!/usr/bin/env python3
"""Four-model workflow with one shared vehicle-mean-speed scale anchor.

Models
------
1. Site 1 only: four joint yield x crosswalk alternatives.
2. Site 2 only: binary yield; pedestrian speed and pedestrian group removed.
3m. Joint identified model: vehicle mean speed is the sole shared coefficient;
    all other eligible effects are estimated separately by site.
4. Final joint model: the sole shared coefficient is vehicle mean speed and all
   other variables follow the user-specified site-only allocation.

Scale convention
----------------
mu_S1 = 1 is fixed. mu_S2 = exp(LOG_MU_S2) is estimated. The shared structural
coefficient B_VEH_MEAN_SPEED identifies mu_S2. All Site 2 covariate terms are
multiplied by mu_S2; alternative-specific constants are not scaled.

Anchor exception
----------------
The user requested vehicle mean speed only at Site 2 in the final allocation.
That is incompatible with using it to identify a relative scale. As the sole
anchor exception, the structural mean-speed coefficient is shared across sites;
all other variables follow the requested site-only allocation. Its effective
Site 2 coefficient is mu_S2 * B_VEH_MEAN_SPEED.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import numpy as np
import pandas as pd
from biogeme import models
from biogeme.expressions import Beta, Variable, exp
from biogeme.results_processing import get_pandas_estimated_parameters
from scipy.stats import chi2
from src.paths import OUTPUT_ROOT, PROCESSED_DATA_ROOT


HERE = Path(__file__).resolve().parent
DATA_FILE = PROCESSED_DATA_ROOT / "modeling_dataset.csv"
OUTPUT_DIR = OUTPUT_ROOT / "behavioral_models"

SCALE_NAME = "LOG_MU_S2"
ANCHOR_NAME = "B_VEH_MEAN_SPEED"
ANCHOR_COLUMN = "Veh_Mean_Speed_fps_z"

Z_SOURCE = {
    "Avg_Ped_Crossing_Speed_Event_fps_z": "Avg_Ped_Crossing_Speed_Event_fps",
    "Ped_Wait_Time_sec_z": "Ped_Wait_Time_sec",
    "Veh_Hard_Stop_Time_sec_z": "Veh_Hard_Stop_Time_sec",
}

# Full non-anchor candidate set for Model 3m. Crossing speed and pedestrian
# group are intentionally Site 1 only, following the user's joint-model revision.
PED_SITE1_ALWAYS = [
    ("Avg_Ped_Crossing_Speed_Event_fps_z", "B_CROSS_SPEED"),
    ("Dummy_Ped_Group", "B_PED_GROUP"),
]
TIME_SITE1 = [("Ped_Morning_Peak_S1", "B_MORNING_PEAK_S1")]
TIME_SITE2 = [("Ped_PM_Peak_S2", "B_PM_PEAK_S2")]

MODEL3_SPLIT_PED = [
    ("Ped_Starting_Position", "B_START_POS"),
    ("Ped_Wait_Time_sec_z", "B_PED_WAIT"),
]
MODEL3_SPLIT_DRIVER = [
    ("Dummy_Midday", "B_MIDDAY"),
    ("Opposing_Traffic_Presence", "B_OPPOSING_TRAF"),
    ("Dummy_Heavy_Vehicle", "B_HEAVY_VEH"),
    ("Veh_Hard_Stop_Time_sec_z", "B_HARD_STOP"),
    ("Veh_Did_Stop_At_Line", "B_STOP_AT_LINE"),
]

# Revised standalone Site 2 model: retain all available Site 2 effects except
# pedestrian crossing speed and pedestrian group, which the user removed.
MODEL2_SITE2 = [
    ("Ped_Starting_Position", "B_START_POS_S2"),
    ("Ped_Wait_Time_sec_z", "B_PED_WAIT_S2"),
    ("Dummy_Midday", "B_MIDDAY_S2"),
    ("Ped_PM_Peak_S2", "B_PM_PEAK_S2"),
    ("Opposing_Traffic_Presence", "B_OPPOSING_TRAF_S2"),
    ("Dummy_Heavy_Vehicle", "B_HEAVY_VEH_S2"),
    ("Veh_Hard_Stop_Time_sec_z", "B_HARD_STOP_S2"),
    ("Veh_Did_Stop_At_Line", "B_STOP_AT_LINE_S2"),
]

# Exact final Model 4 allocation requested by the user.
MODEL4_PED_SITE1 = [
    ("Ped_Starting_Position", "B_START_POS_S1"),
    ("Avg_Ped_Crossing_Speed_Event_fps_z", "B_CROSS_SPEED_S1"),
    ("Dummy_Ped_Group", "B_PED_GROUP_S1"),
    ("Ped_Wait_Time_sec_z", "B_PED_WAIT_S1"),
    ("Ped_Morning_Peak_S1", "B_MORNING_PEAK_S1"),
]
MODEL4_DRIVER_SITE1 = [
    ("Dummy_Midday", "B_MIDDAY_S1"),
    ("Opposing_Traffic_Presence", "B_OPPOSING_TRAF_S1"),
    ("Dummy_Heavy_Vehicle", "B_HEAVY_VEH_S1"),
]
# Model 1 is the unrestricted Site 1 benchmark, so it retains the two
# stopping-related effects that Model 4 deliberately excludes at Site 1.
MODEL1_DRIVER_SITE1 = MODEL4_DRIVER_SITE1 + [
    ("Veh_Hard_Stop_Time_sec_z", "B_HARD_STOP_S1"),
    ("Veh_Did_Stop_At_Line", "B_STOP_AT_LINE_S1"),
]
MODEL4_SITE2 = [
    ("Ped_PM_Peak_S2", "B_PM_PEAK_S2"),
    ("Veh_Hard_Stop_Time_sec_z", "B_HARD_STOP_S2"),
    ("Veh_Did_Stop_At_Line", "B_STOP_AT_LINE_S2"),
]


def zscore(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    standard_deviation = numeric.std()
    if not np.isfinite(standard_deviation) or standard_deviation == 0:
        return numeric * 0.0
    return (numeric - numeric.mean()) / standard_deviation


def build_joint_choice(df: pd.DataFrame) -> pd.Series:
    yielded = pd.to_numeric(df["Veh_Did_Yield_To_Ped"], errors="coerce")
    crosswalk = pd.to_numeric(df["Ped_Used_Crosswalk"], errors="coerce")
    return pd.Series(
        np.select(
            [
                (yielded == 0) & (crosswalk == 0),
                (yielded == 0) & (crosswalk == 1),
                (yielded == 1) & (crosswalk == 0),
                (yielded == 1) & (crosswalk == 1),
            ],
            [1, 2, 3, 4],
            default=-1,
        ),
        index=df.index,
        dtype=int,
    )


def prepare_data() -> pd.DataFrame:
    raw = pd.read_csv(DATA_FILE)
    raw["IS_SITE2"] = (raw["Site_ID"].astype(str) == "Site 2").astype(int)
    df = raw.copy()

    for z_column, source_column in Z_SOURCE.items():
        df[z_column] = zscore(df[source_column])
    df[ANCHOR_COLUMN] = zscore(df["Veh_Mean_Speed_fps"])
    df["Ped_Morning_Peak_S1"] = df["Dummy_Morning_Peak"] * (1 - df["IS_SITE2"])
    df["Ped_PM_Peak_S2"] = df["Dummy_PM_Peak"] * df["IS_SITE2"]
    df["JOINT_CHOICE"] = build_joint_choice(df)
    df["Y_BIN"] = np.where(df["Veh_Did_Yield_To_Ped"] == 1, 2, 1).astype(int)
    df["SOURCE_CHOICE"] = np.where(
        df["IS_SITE2"] == 0, df["JOINT_CHOICE"], 4 + df["Y_BIN"]
    ).astype(int)

    required = sorted(
        {
            "IS_SITE2",
            "JOINT_CHOICE",
            "Y_BIN",
            "SOURCE_CHOICE",
            ANCHOR_COLUMN,
            *[column for column, _ in PED_SITE1_ALWAYS],
            *[column for column, _ in TIME_SITE1],
            *[column for column, _ in TIME_SITE2],
            *[column for column, _ in MODEL3_SPLIT_PED],
            *[column for column, _ in MODEL3_SPLIT_DRIVER],
        }
    )
    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=required).copy()
    df = df[df["JOINT_CHOICE"] > 0].reset_index(drop=True)
    return df


def terms(variable_specs: list[tuple[str, str]]):
    value = 0
    for column, parameter in variable_specs:
        value += Beta(parameter, 0, None, None, 0) * Variable(column)
    return value


def split_terms(
    variable_specs: list[tuple[str, str]],
    site_suffix: str,
):
    value = 0
    for column, base in variable_specs:
        value += Beta(f"{base}_{site_suffix}", 0, None, None, 0) * Variable(column)
    return value


def anchor_term():
    return Beta(ANCHOR_NAME, 0, None, None, 0) * Variable(ANCHOR_COLUMN)


def site1_utilities(pedestrian, driver):
    return {
        1: 0,
        2: Beta("ASC_ALT2_S1", 0, None, None, 0) + pedestrian,
        3: Beta("ASC_ALT3_S1", 0, None, None, 0) + driver,
        4: Beta("ASC_ALT4_S1", 0, None, None, 0) + pedestrian + driver,
    }


def site2_utilities(systematic, *, scaled: bool):
    mu = exp(Beta(SCALE_NAME, 0, None, None, 0)) if scaled else 1
    return {
        1: 0,
        2: Beta("ASC_YIELD_S2", 0, None, None, 0) + mu * systematic,
    }


def model1_loglike():
    pedestrian = terms(MODEL4_PED_SITE1)
    driver = terms(MODEL1_DRIVER_SITE1) + anchor_term()
    return models.loglogit(
        site1_utilities(pedestrian, driver),
        {1: 1, 2: 1, 3: 1, 4: 1},
        Variable("JOINT_CHOICE"),
    )


def model2_loglike():
    # Only pedestrian crossing speed and pedestrian group are removed.
    systematic = terms(MODEL2_SITE2) + anchor_term()
    return models.loglogit(
        site2_utilities(systematic, scaled=False),
        {1: 1, 2: 1},
        Variable("Y_BIN"),
    )


def joint_from_site_utilities(site1_v, site2_v):
    is_site2 = Variable("IS_SITE2")
    utilities = {
        1: site1_v[1],
        2: site1_v[2],
        3: site1_v[3],
        4: site1_v[4],
        5: site2_v[1],
        6: site2_v[2],
    }
    availability = {
        1: 1 - is_site2,
        2: 1 - is_site2,
        3: 1 - is_site2,
        4: 1 - is_site2,
        5: is_site2,
        6: is_site2,
    }
    return models.loglogit(utilities, availability, Variable("SOURCE_CHOICE"))


def model3m_loglike():
    # One shared anchor. All other common candidates receive S1/S2 parameters.
    ped_s1 = split_terms(MODEL3_SPLIT_PED, "S1") + terms(PED_SITE1_ALWAYS + TIME_SITE1)
    ped_s2 = split_terms(MODEL3_SPLIT_PED, "S2") + terms(TIME_SITE2)
    driver_s1 = split_terms(MODEL3_SPLIT_DRIVER, "S1") + anchor_term()
    driver_s2 = split_terms(MODEL3_SPLIT_DRIVER, "S2") + anchor_term()
    site1_v = site1_utilities(ped_s1, driver_s1)
    site2_v = site2_utilities(ped_s2 + driver_s2, scaled=True)
    return joint_from_site_utilities(site1_v, site2_v)


def model4_loglike():
    # Exact requested allocation: no non-anchor coefficient appears at both sites.
    ped_s1 = terms(MODEL4_PED_SITE1)
    driver_s1 = terms(MODEL4_DRIVER_SITE1) + anchor_term()
    site2_systematic = terms(MODEL4_SITE2) + anchor_term()
    site1_v = site1_utilities(ped_s1, driver_s1)
    site2_v = site2_utilities(site2_systematic, scaled=True)
    return joint_from_site_utilities(site1_v, site2_v)


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def get_parameter_table(results) -> pd.DataFrame:
    table = get_pandas_estimated_parameters(estimation_results=results)
    return table.set_index("Name") if "Name" in table.columns else table


def column_matching(table: pd.DataFrame, *words: str) -> str:
    needed = {word.lower() for word in words}
    for column in table.columns:
        normalized = str(column).lower().replace(".", " ").replace("-", " ")
        if needed <= set(normalized.split()):
            return str(column)
    raise KeyError(f"No column contains {needed}; columns={list(table.columns)}")


def display_parameter_table(parameters: pd.DataFrame) -> pd.DataFrame:
    """Return publication-scale parameters while retaining the internal estimates."""
    table = parameters.reset_index().copy()
    if SCALE_NAME not in table["Name"].values:
        return table

    se_column = column_matching(parameters, "robust", "std", "err")
    scale_row = table["Name"].eq(SCALE_NAME)
    log_mu = float(table.loc[scale_row, "Value"].iloc[0])
    log_mu_se = float(table.loc[scale_row, se_column].iloc[0])
    mu = float(np.exp(log_mu))

    table.loc[scale_row, "Name"] = "MU_S2"
    table.loc[scale_row, "Value"] = mu
    table.loc[scale_row, se_column] = mu * log_mu_se
    table["Null hypothesis"] = "parameter = 0"
    table.loc[scale_row, "Null hypothesis"] = "MU_S2 = 1"
    return table


def make_html_self_contained(path: Path, parameters: pd.DataFrame) -> None:
    """Make the report local-browser safe and show the scale on its natural scale."""
    if not path.is_file():
        return
    report = path.read_text(encoding="utf-8")
    report = report.replace(
        '<script src="http://transp-or.epfl.ch/biogeme/sorttable.js"></script>\n',
        "",
    )
    if not report.lstrip().lower().startswith("<!doctype html>"):
        report = "<!DOCTYPE html>\n" + report

    if SCALE_NAME in parameters.index:
        se_column = column_matching(parameters, "robust", "std", "err")
        t_column = column_matching(parameters, "robust", "t", "stat")
        p_column = column_matching(parameters, "robust", "p", "value")
        log_mu = float(parameters.loc[SCALE_NAME, "Value"])
        log_mu_se = float(parameters.loc[SCALE_NAME, se_column])
        mu = float(np.exp(log_mu))
        mu_se = mu * log_mu_se
        test_statistic = float(parameters.loc[SCALE_NAME, t_column])
        p_value = float(parameters.loc[SCALE_NAME, p_column])
        scale_pattern = re.compile(
            r'<tr class=biostyle><td>(\d+)</td><td>LOG_MU_S2</td>'
            r'<td>[^<]*</td><td>[^<]*</td><td>[^<]*</td><td>[^<]*</td></tr>'
        )
        match = scale_pattern.search(report)
        if match:
            replacement = (
                f'<tr class=biostyle><td>{match.group(1)}</td><td>MU_S2</td>'
                f'<td>{mu:.3f}</td><td>{mu_se:.3f}</td>'
                f'<td>{test_statistic:.3f}</td><td>{p_value:.3f}</td></tr>'
            )
            report = report[: match.start()] + replacement + report[match.end() :]
            table_end = report.find("</table>", match.start() + len(replacement))
            if table_end >= 0:
                note = (
                    '<p><strong>Scale parameter note:</strong> MU_S2 is displayed as '
                    'exp(LOG_MU_S2). Its robust standard error uses the delta method; '
                    'the robust t-statistic and p-value test H0: MU_S2 = 1.</p>'
                )
                insertion = table_end + len("</table>")
                report = report[:insertion] + note + report[insertion:]
    path.write_text(report, encoding="utf-8")


@dataclass
class Fit:
    name: str
    results: object
    parameters: pd.DataFrame
    sample_size: int
    log_likelihood: float
    number_parameters: int
    aic: float
    bic: float
    converged: bool


def estimate(name: str, dataframe: pd.DataFrame, loglike) -> Fit:
    database = db.Database(name, dataframe.select_dtypes(include=["number"]))
    with working_directory(OUTPUT_DIR):
        for pattern in (
            f"{name}*.html",
            f"{name}*.pickle",
            f"{name}*.yaml",
            f"__{name}.iter",
            f"{name}.iter",
        ):
            for stale in OUTPUT_DIR.glob(pattern):
                stale.unlink()
        biogeme_object = bio.BIOGEME(
            database,
            loglike,
            generate_html=True,
            generate_yaml=False,
            save_iterations=False,
            optimization_algorithm="simple_bounds",
            max_iterations=5000,
        )
        biogeme_object.model_name = name
        results = biogeme_object.estimate(recycle=False)

    parameters = get_parameter_table(results)
    make_html_self_contained(OUTPUT_DIR / f"{name}.html", parameters)
    parameters.to_csv(OUTPUT_DIR / f"{name}_parameters_internal.csv")
    display_parameter_table(parameters).to_csv(
        OUTPUT_DIR / f"{name}_parameters.csv", index=False
    )
    ll = float(results.final_loglikelihood)
    k = int(results.number_of_free_parameters)
    n = int(results.number_of_observations)
    return Fit(
        name=name,
        results=results,
        parameters=parameters,
        sample_size=n,
        log_likelihood=ll,
        number_parameters=k,
        aic=-2 * ll + 2 * k,
        bic=-2 * ll + np.log(n) * k,
        converged=bool(getattr(results, "convergence", True)),
    )


def fit_row(fit: Fit) -> dict:
    row = {
        "model": fit.name,
        "N": fit.sample_size,
        "parameters": fit.number_parameters,
        "log_likelihood": fit.log_likelihood,
        "AIC": fit.aic,
        "BIC": fit.bic,
        "converged": fit.converged,
        "anchor": ANCHOR_NAME if SCALE_NAME in fit.parameters.index else "n/a",
        "mu_S1": 1.0,
        "log_mu_S2": np.nan,
        "mu_S2": np.nan,
        "mu_S2_CI_low": np.nan,
        "mu_S2_CI_high": np.nan,
        "p_mu_S2_equals_1": np.nan,
    }
    if SCALE_NAME in fit.parameters.index:
        se_column = column_matching(fit.parameters, "robust", "std", "err")
        p_column = column_matching(fit.parameters, "robust", "p", "value")
        log_mu = float(fit.parameters.loc[SCALE_NAME, "Value"])
        standard_error = float(fit.parameters.loc[SCALE_NAME, se_column])
        row.update(
            {
                "log_mu_S2": log_mu,
                "mu_S2": float(np.exp(log_mu)),
                "mu_S2_CI_low": float(np.exp(log_mu - 1.96 * standard_error)),
                "mu_S2_CI_high": float(np.exp(log_mu + 1.96 * standard_error)),
                "p_mu_S2_equals_1": float(fit.parameters.loc[SCALE_NAME, p_column]),
            }
        )
    return row


def specification_table() -> pd.DataFrame:
    rows = [
        ("Vehicle mean speed (pooled z)", "shared anchor", "shared anchor"),
        ("Starting position", "Site 1", "excluded"),
        ("Pedestrian crossing speed", "Site 1", "excluded"),
        ("Pedestrian group", "Site 1", "excluded"),
        ("Pedestrian wait time", "Site 1", "excluded"),
        ("Morning peak", "Site 1", "excluded"),
        ("Midday", "Site 1", "excluded"),
        ("PM peak", "excluded", "Site 2"),
        ("Opposing traffic", "Site 1", "excluded"),
        ("Heavy vehicle", "Site 1", "excluded"),
        ("Vehicle hard-stop time", "excluded", "Site 2"),
        ("Vehicle stopped at stop line", "excluded", "Site 2"),
    ]
    return pd.DataFrame(rows, columns=["variable", "Model4_Site1", "Model4_Site2"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    specification_table().to_csv(OUTPUT_DIR / "model4_specification.csv", index=False)

    site1 = data[data["IS_SITE2"] == 0].copy()
    site2 = data[data["IS_SITE2"] == 1].copy()
    print(f"Sample: Site 1={len(site1)}, Site 2={len(site2)}, total={len(data)}")
    print(f"Sole shared anchor: {ANCHOR_NAME} ({ANCHOR_COLUMN})")

    fitted = [
        estimate("Model1_Site1_Only", site1, model1_loglike()),
        estimate("Model2_Site2_Only_Revised", site2, model2_loglike()),
        estimate("Model3m_Joint_OneAnchor_Separate", data, model3m_loglike()),
        estimate("Model4_Final_OneAnchor_SiteSpecific", data, model4_loglike()),
    ]
    comparison = pd.DataFrame([fit_row(fit) for fit in fitted])

    model3m, model4 = fitted[2], fitted[3]
    df_difference = model3m.number_parameters - model4.number_parameters
    lr_statistic = max(2 * (model3m.log_likelihood - model4.log_likelihood), 0.0)
    lr_test = pd.DataFrame(
        [
            {
                "unrestricted_model": model3m.name,
                "restricted_model": model4.name,
                "LR_statistic": lr_statistic,
                "degrees_of_freedom": df_difference,
                "p_value": float(chi2.sf(lr_statistic, df_difference)),
                "null_hypothesis": "Model 4 site-only exclusions are jointly valid",
            }
        ]
    )

    comparison.to_csv(OUTPUT_DIR / "four_model_comparison.csv", index=False)
    lr_test.to_csv(OUTPUT_DIR / "model3m_vs_model4_LR_test.csv", index=False)

    with pd.ExcelWriter(
        OUTPUT_DIR / "final_one_anchor_model_results.xlsx", engine="xlsxwriter"
    ) as writer:
        comparison.to_excel(writer, sheet_name="Model comparison", index=False)
        lr_test.to_excel(writer, sheet_name="Model3m vs Model4 LR", index=False)
        specification_table().to_excel(writer, sheet_name="Model4 specification", index=False)
        for fit in fitted:
            sheet = fit.name.replace("Model", "M")[:31]
            display_parameter_table(fit.parameters).to_excel(
                writer, sheet_name=sheet, index=False
            )
        header = writer.book.add_format({"bold": True, "bg_color": "#D9EAF7"})
        for worksheet in writer.sheets.values():
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, worksheet.dim_rowmax, worksheet.dim_colmax)
            worksheet.set_row(0, None, header)
            worksheet.set_column(0, worksheet.dim_colmax, 20)

    print("\nModel comparison")
    print(comparison.to_string(index=False))
    print("\nModel 3m versus Model 4")
    print(lr_test.to_string(index=False))
    print(f"\nSaved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
