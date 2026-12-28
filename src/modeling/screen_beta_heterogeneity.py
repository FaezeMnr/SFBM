#!/usr/bin/env python3
"""Reproduce final site models and screen their slopes for heterogeneity."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, roots_hermitenorm
from scipy.stats import chi2, norm
from src.paths import DERIVED_DATA_ROOT, OUTPUT_ROOT, PROCESSED_DATA_ROOT, REPO_ROOT


PROJECT = REPO_ROOT
SOURCE = PROCESSED_DATA_ROOT / "modeling_dataset.csv"
REFERENCE_DIR = OUTPUT_ROOT / "reference_models"
SPEC_PATH = PROJECT / "config" / "heterogeneity_spec.json"
DERIVED = DERIVED_DATA_ROOT
OUTPUTS = OUTPUT_ROOT / "heterogeneity"
PARAMETERS = OUTPUTS / "parameters"
TABLES = OUTPUTS / "tables"
MANUSCRIPT = OUTPUTS / "manuscript"

PREDICTORS = [
    "Dummy_Midday",
    "Opposing_Traffic_Presence",
    "Dummy_Heavy_Vehicle",
    "Veh_Mean_Speed_fps_z",
]
LABELS = {
    "Dummy_Midday": "Midday period",
    "Opposing_Traffic_Presence": "Opposing-traffic presence",
    "Dummy_Heavy_Vehicle": "Heavy vehicle",
    "Veh_Mean_Speed_fps_z": "Mean vehicle speed (standardized)",
}
PARAMETER_NAMES = ["ASC_YIELD", *(f"B_{column}" for column in PREDICTORS)]


@dataclass(frozen=True)
class Candidate:
    site: int
    column: str

    @property
    def label(self):
        return LABELS[self.column]

    @property
    def parameter(self):
        return f"B_{self.column}"

    @property
    def sigma_parameter(self):
        return f"SD_{self.column}"

    @property
    def model(self):
        return f"Final_S{self.site}_RP_{self.column}"


def candidates():
    return [Candidate(site, column) for site in (1, 2) for column in PREDICTORS]


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_relative(path: Path) -> str:
    """Store portable provenance paths in generated manifests and tables."""
    return str(path.resolve().relative_to(PROJECT.resolve()))


def load_spec():
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def zscore(series: pd.Series):
    numeric = pd.to_numeric(series, errors="coerce")
    standard_deviation = numeric.std()
    if not np.isfinite(standard_deviation) or standard_deviation == 0:
        return numeric * 0.0
    return (numeric - numeric.mean()) / standard_deviation


def prepare_data(spec):
    raw = pd.read_csv(SOURCE, low_memory=False)
    required = {
        "Video",
        "Veh_ID",
        "Ped_ID",
        "Site_ID",
        "Veh_Did_Yield_To_Ped",
        "Dummy_Midday",
        "Opposing_Traffic_Presence",
        "Dummy_Heavy_Vehicle",
        "Veh_Mean_Speed_fps",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required source columns: {missing}")

    data = raw.copy()
    data["Site_2"] = (data["Site_ID"].astype(str) == "Site 2").astype(int)
    data["Veh_Mean_Speed_fps_z"] = zscore(data["Veh_Mean_Speed_fps"])
    used = ["Veh_Did_Yield_To_Ped", "Site_2", *PREDICTORS]
    data = data.dropna(subset=used).copy()
    for column in used:
        data[column] = pd.to_numeric(data[column], errors="raise")
    data["Y_BIN"] = data["Veh_Did_Yield_To_Ped"].astype(int) + 1

    counts = data["Site_2"].value_counts().to_dict()
    if counts.get(0, 0) != int(spec["site_1_expected"]):
        raise ValueError(f"Expected Site 1 N={spec['site_1_expected']}, got {counts.get(0, 0)}")
    if counts.get(1, 0) != int(spec["site_2_expected"]):
        raise ValueError(f"Expected Site 2 N={spec['site_2_expected']}, got {counts.get(1, 0)}")
    if not set(data["Y_BIN"].unique()).issubset({1, 2}):
        raise ValueError("Yield outcome must be binary")

    DERIVED.mkdir(parents=True, exist_ok=True)
    frozen_columns = [
        "Video",
        "Veh_ID",
        "Ped_ID",
        "Site_ID",
        "Site_2",
        "Veh_Did_Yield_To_Ped",
        "Y_BIN",
        "Veh_Mean_Speed_fps",
        *PREDICTORS,
    ]
    frozen = DERIVED / "final_independent_yielding_cohort.csv"
    data[frozen_columns].to_csv(frozen, index=False)
    manifest = {
        "source_path": repository_relative(SOURCE),
        "source_sha256": sha256(SOURCE),
        "frozen_path": repository_relative(frozen),
        "frozen_sha256": sha256(frozen),
        "rows": len(data),
        "site_counts": {"Site 1": counts.get(0, 0), "Site 2": counts.get(1, 0)},
        "outcome_counts": {
            f"Site {site + 1}, Y={outcome}": int(count)
            for (site, outcome), count in data.groupby(["Site_2", "Y_BIN"]).size().items()
        },
    }
    (DERIVED / "cohort_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return data


def design_for_site(data, site):
    subset = data.loc[data["Site_2"].eq(site - 1)].copy()
    design = np.column_stack(
        [np.ones(len(subset)), *(subset[column].to_numpy(float) for column in PREDICTORS)]
    )
    sign = np.where(subset["Y_BIN"].to_numpy() == 2, 1.0, -1.0)
    return subset, design, sign


def fixed_nll_and_gradient(beta, design, sign):
    signed_utility = sign * (design @ beta)
    nll = float(np.logaddexp(0.0, -signed_utility).sum())
    score = sign * (1.0 - expit(signed_utility))
    return nll, -(design.T @ score)


def reference_files(site):
    base = f"Binary_Yield_Alone_Independent_Site{site}"
    return (
        REFERENCE_DIR / f"{base}_parameters.csv",
        REFERENCE_DIR / f"{base}_fit_summary.txt",
    )


def read_reference(site):
    parameter_path, fit_path = reference_files(site)
    parameters = pd.read_csv(parameter_path).set_index("Name")
    beta = np.array([float(parameters.loc[name, "Value"]) for name in PARAMETER_NAMES])
    text = fit_path.read_text(encoding="utf-8")
    match = re.search(r"Log-likelihood =\s*([-+0-9.eE]+)", text)
    if not match:
        raise ValueError(f"Could not read reference log likelihood from {fit_path}")
    return beta, float(match.group(1)), parameter_path, fit_path


def fit_fixed_site(data, site):
    subset, design, sign = design_for_site(data, site)
    reference_beta, reference_ll, parameter_path, fit_path = read_reference(site)
    result = minimize(
        fixed_nll_and_gradient,
        reference_beta,
        args=(design, sign),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-9, "maxiter": 3000},
    )
    # The reference estimate is already at the optimum. Numerical BFGS may report
    # precision loss while leaving it unchanged, so reproduction is judged by the
    # likelihood, gradient, and coefficient agreement rather than the status text.
    beta = result.x
    ll = -float(result.fun)
    _, gradient = fixed_nll_and_gradient(beta, design, sign)
    coefficient_difference = float(np.max(np.abs(beta - reference_beta)))
    likelihood_difference = abs(ll - reference_ll)
    gradient_max = float(np.max(np.abs(gradient)))
    reproduced = bool(
        coefficient_difference < 1e-3
        and likelihood_difference < 1e-5
        and gradient_max < 1e-4
    )
    if not reproduced:
        raise RuntimeError(
            f"Site {site} fixed model reproduction failed: coefficient difference "
            f"{coefficient_difference}, likelihood difference {likelihood_difference}, "
            f"gradient {gradient_max}"
        )
    parameter_table = pd.DataFrame({"Name": PARAMETER_NAMES, "Value": beta})
    parameter_table.to_csv(
        PARAMETERS / f"Fixed_Final_Independent_Site{site}_parameters.csv", index=False
    )
    metrics = {
        "site": site,
        "N": len(subset),
        "parameters": len(beta),
        "log_likelihood": ll,
        "AIC": -2.0 * ll + 2.0 * len(beta),
        "BIC": -2.0 * ll + math.log(len(subset)) * len(beta),
        "reference_log_likelihood": reference_ll,
        "absolute_log_likelihood_difference": likelihood_difference,
        "maximum_absolute_coefficient_difference": coefficient_difference,
        "maximum_absolute_gradient": gradient_max,
        "reproduced": reproduced,
        "reference_parameter_path": repository_relative(parameter_path),
        "reference_fit_path": repository_relative(fit_path),
    }
    return subset, design, sign, beta, metrics


def quadrature_rule(number_of_nodes):
    nodes, weights = roots_hermitenorm(number_of_nodes)
    return nodes, np.log(weights / np.sqrt(2.0 * np.pi))


def random_nll_and_gradient(theta, design, sign, random_column, nodes, log_weights):
    beta = theta[:-1]
    sigma = theta[-1]
    x_random = design[:, random_column]
    eta_draw = (
        (design @ beta)[:, None]
        + sigma * x_random[:, None] * nodes[None, :]
    )
    signed_eta = sign[:, None] * eta_draw
    log_probability = -np.logaddexp(0.0, -signed_eta)
    log_terms = log_weights[None, :] + log_probability
    log_integrated = logsumexp(log_terms, axis=1)
    nll = -float(log_integrated.sum())

    posterior = np.exp(log_terms - log_integrated[:, None])
    probability = expit(signed_eta)
    score_eta = sign[:, None] * (1.0 - probability)
    average_score = np.sum(posterior * score_eta, axis=1)
    gradient_beta = design.T @ average_score
    gradient_sigma = np.sum(
        posterior * score_eta * x_random[:, None] * nodes[None, :]
    )
    return nll, -np.concatenate([gradient_beta, [gradient_sigma]])


def fit_random(candidate, design, sign, fixed_beta, spec, nodes, suffix=""):
    random_column = PARAMETER_NAMES.index(candidate.parameter)
    quadrature_nodes, log_weights = quadrature_rule(nodes)
    bounds = [(None, None)] * len(fixed_beta) + [
        (0.0, float(spec["sigma_upper_bound"]))
    ]
    attempts = []
    fitted = []
    for sigma_start in spec["sigma_starting_values"]:
        initial = np.concatenate([fixed_beta, [float(sigma_start)]])
        result = minimize(
            random_nll_and_gradient,
            initial,
            args=(design, sign, random_column, quadrature_nodes, log_weights),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 4000, "ftol": 1e-12, "gtol": 1e-7, "maxls": 60},
        )
        fitted.append(result)
        attempts.append(
            {
                "model": f"{candidate.model}{suffix}",
                "site": candidate.site,
                "variable": candidate.label,
                "sigma_start": float(sigma_start),
                "converged": bool(result.success),
                "log_likelihood": -float(result.fun),
                "iterations": int(result.nit),
                "function_evaluations": int(result.nfev),
                "message": str(result.message),
            }
        )
    converged = [result for result in fitted if result.success and np.isfinite(result.fun)]
    pool = converged if converged else [result for result in fitted if np.isfinite(result.fun)]
    if not pool:
        raise RuntimeError(f"No finite solution for {candidate.model}{suffix}")
    best = min(pool, key=lambda result: result.fun)
    sigma = float(best.x[-1])
    pd.DataFrame(
        {
            "Name": [*PARAMETER_NAMES, candidate.sigma_parameter],
            "Value": best.x,
            "at_lower_bound": [False] * len(fixed_beta) + [sigma <= 1e-8],
            "at_upper_bound": [False] * len(fixed_beta)
            + [sigma >= float(spec["sigma_upper_bound"]) - 1e-6],
        }
    ).to_csv(PARAMETERS / f"{candidate.model}{suffix}_parameters.csv", index=False)
    return best, attempts


def screen_row(candidate, result, attempts, baseline, spec):
    mean = float(result.x[PARAMETER_NAMES.index(candidate.parameter)])
    sigma = float(result.x[-1])
    ll = -float(result.fun)
    lr = max(0.0, 2.0 * (ll - baseline["log_likelihood"]))
    boundary_p = 0.5 * float(chi2.sf(lr, 1)) if lr > 0 else 1.0
    at_upper = sigma >= float(spec["sigma_upper_bound"]) - 1e-6
    if sigma > 1e-10:
        probability_positive = float(norm.cdf(mean / sigma))
    else:
        probability_positive = float(mean > 0) if mean != 0 else 0.5
    number_of_parameters = baseline["parameters"] + 1
    aic = -2.0 * ll + 2.0 * number_of_parameters
    return {
        "model": candidate.model,
        "site": candidate.site,
        "variable": candidate.label,
        "column": candidate.column,
        "mean_parameter": candidate.parameter,
        "mean": mean,
        "sigma_parameter": candidate.sigma_parameter,
        "sigma": sigma,
        "sigma_at_upper_bound": at_upper,
        "N": baseline["N"],
        "parameters": number_of_parameters,
        "log_likelihood": ll,
        "AIC": aic,
        "BIC": -2.0 * ll + math.log(baseline["N"]) * number_of_parameters,
        "LR_vs_fixed": lr,
        "LR_boundary_p": boundary_p,
        "delta_AIC_vs_fixed": aic - baseline["AIC"],
        "probability_beta_positive": probability_positive,
        "probability_beta_negative": 1.0 - probability_positive,
        "converged": bool(result.success),
        "optimization_attempts": len(attempts),
        "screen_supported_raw_5pct": bool(
            result.success and boundary_p < 0.05 and sigma > 1e-8 and not at_upper
        ),
    }


def add_bh_fdr(screening):
    result = screening.copy()
    pvalues = np.where(
        result["converged"].to_numpy(bool),
        result["LR_boundary_p"].to_numpy(float),
        1.0,
    )
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    m = len(ranked)
    adjusted = np.minimum.accumulate(
        (ranked * m / np.arange(1, m + 1))[::-1]
    )[::-1]
    qvalues = np.empty(m)
    qvalues[order] = np.clip(adjusted, 0.0, 1.0)
    result["BH_FDR_q"] = qvalues
    result["screen_supported_FDR_5pct"] = (
        result["screen_supported_raw_5pct"] & result["BH_FDR_q"].lt(0.05)
    )
    return result


def variable_audit(data):
    rows = []
    for candidate in candidates():
        values = data.loc[data["Site_2"].eq(candidate.site - 1), candidate.column]
        rows.append(
            {
                "site": candidate.site,
                "variable": candidate.label,
                "column": candidate.column,
                "N": int(values.notna().sum()),
                "unique_values": int(values.nunique()),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "zero_share": float(values.eq(0).mean()),
            }
        )
    return pd.DataFrame(rows)


def write_summary(baselines, screening, stability, spec):
    raw = screening.loc[screening["screen_supported_raw_5pct"]]
    fdr = screening.loc[screening["screen_supported_FDR_5pct"]]
    upper = stability.loc[stability["any_sigma_at_upper_bound"]]
    lines = [
        "# Final independent yielding models: beta heterogeneity",
        "",
        "Both fixed models were reproduced from the exact previous-paper cohort and "
        "specification before any random coefficient was introduced.",
        "",
        "## Fixed-model reproduction",
        "",
    ]
    for _, row in baselines.sort_values("site").iterrows():
        lines.append(
            f"- Site {int(row['site'])}: N={int(row['N'])}, LL={row['log_likelihood']:.6f}, "
            f"AIC={row['AIC']:.3f}, reproduced={row['reproduced']}."
        )
    upper_text = (
        "No slope reached the sigma upper bound in either calculation."
        if upper.empty
        else f"{len(upper)} slope(s) reached the sigma upper bound in the primary or "
        "validation calculation and are flagged as weakly identified."
    )
    lines.extend(
        [
            "",
            "## Random-coefficient screen",
            "",
            f"Eight slopes were screened one at a time using normal mixing and "
            f"{spec['quadrature_nodes']}-node Gauss-Hermite quadrature.",
            "",
        ]
    )
    if raw.empty:
        lines.append(
            "No slope met the unadjusted 5% boundary-adjusted likelihood-ratio screen."
        )
    else:
        lines.append(f"{len(raw)} slope(s) met the unadjusted 5% screen:")
        lines.append("")
        for _, row in raw.sort_values("LR_boundary_p").iterrows():
            lines.append(
                f"- Site {int(row['site'])}, {row['variable']}: mean={row['mean']:.4f}, "
                f"sigma={row['sigma']:.4f}, LR={row['LR_vs_fixed']:.3f}, "
                f"p={row['LR_boundary_p']:.4g}, BH q={row['BH_FDR_q']:.4g}."
            )
    lines.extend(
        [
            "",
            "## Multiplicity and stability",
            "",
            f"{len(fdr)} slope(s) remained supported at BH-FDR 5%.",
            f"{int(stability['inferentially_stable'].sum())} of 8 decisions were stable "
            f"when quadrature increased to {spec['validation_quadrature_nodes']} nodes.",
            upper_text,
            "",
            "## Interpretation",
            "",
            "- A supported sigma indicates unobserved variation in a coefficient; it "
            "does not show that the raw predictor is normally distributed.",
            "- Heterogeneity-in-the-mean models should be considered only for supported "
            "and identified random coefficients, using prespecified moderators.",
            "- Event mean speed and event-wide opposing traffic are retained here to "
            "reproduce the previous paper exactly. The pre-decision project remains the "
            "outcome-leakage sensitivity analysis.",
        ]
    )
    (OUTPUTS / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manuscript_note(baselines, screening, stability):
    top = screening.sort_values("LR_boundary_p").iloc[0]
    text = f"""# Primary Heterogeneity Analysis: Draft Note

## Design

The exact final independent binary-yielding models from the previous paper were
reproduced at Site 1 (N = {int(baselines.loc[baselines.site.eq(1), 'N'].iloc[0])})
and Site 2 (N = {int(baselines.loc[baselines.site.eq(2), 'N'].iloc[0])}). Four
slopes per site were screened individually as normally distributed random
coefficients. Boundary-adjusted likelihood-ratio inference and Benjamini-Hochberg
FDR were used across the eight prespecified tests. Every model was repeated with
300-node quadrature.

## Result placeholder

The smallest boundary-adjusted p-value was {top['LR_boundary_p']:.4g} for Site
{int(top['site'])} {top['variable'].lower()}. The minimum BH q-value was
{screening['BH_FDR_q'].min():.4g}. The screen supported
{int(screening['screen_supported_raw_5pct'].sum())} coefficient(s) before FDR and
{int(screening['screen_supported_FDR_5pct'].sum())} after FDR. Inferential
decisions were stable for {int(stability['inferentially_stable'].sum())} of eight
models.

## Interpretation boundary

This analysis tests whether the effects reported in the previous paper conceal
normally distributed unobserved heterogeneity. It does not test whether the raw
variables are normally distributed. Heterogeneity-in-the-mean specifications and
alternative mixing distributions should be estimated only for random parameters
that pass the screen and remain identified.
"""
    (MANUSCRIPT / "PRIMARY_FINAL_MODELS_RESULTS_DRAFT.md").write_text(text, encoding="utf-8")


def main():
    spec = load_spec()
    for directory in (DERIVED, OUTPUTS, PARAMETERS, TABLES, MANUSCRIPT):
        directory.mkdir(parents=True, exist_ok=True)
    data = prepare_data(spec)
    variable_audit(data).to_csv(TABLES / "candidate_variable_audit.csv", index=False)

    site_objects = {}
    baseline_rows = []
    for site in (1, 2):
        subset, design, sign, beta, metrics = fit_fixed_site(data, site)
        site_objects[site] = (subset, design, sign, beta, metrics)
        baseline_rows.append(metrics)
    baselines = pd.DataFrame(baseline_rows)
    baselines.to_csv(OUTPUTS / "fixed_model_reproduction.csv", index=False)

    screen_rows = []
    attempts = []
    for index, candidate in enumerate(candidates(), 1):
        print(f"[{index:02d}/08] Site {candidate.site}: {candidate.label}", flush=True)
        _, design, sign, beta, baseline = site_objects[candidate.site]
        result, model_attempts = fit_random(
            candidate,
            design,
            sign,
            beta,
            spec,
            int(spec["quadrature_nodes"]),
        )
        attempts.extend(model_attempts)
        screen_rows.append(screen_row(candidate, result, model_attempts, baseline, spec))
    screening = add_bh_fdr(pd.DataFrame(screen_rows)).sort_values(
        ["LR_boundary_p", "delta_AIC_vs_fixed", "site", "variable"]
    )
    screening.to_csv(OUTPUTS / "normal_random_parameter_screen.csv", index=False)
    pd.DataFrame(attempts).to_csv(OUTPUTS / "optimization_attempts.csv", index=False)

    validation_rows = []
    validation_attempts = []
    validation_nodes = int(spec["validation_quadrature_nodes"])
    for index, candidate in enumerate(candidates(), 1):
        print(
            f"[validation {index:02d}/08] Site {candidate.site}: {candidate.label}",
            flush=True,
        )
        _, design, sign, beta, baseline = site_objects[candidate.site]
        result, model_attempts = fit_random(
            candidate,
            design,
            sign,
            beta,
            spec,
            validation_nodes,
            suffix=f"_Q{validation_nodes}",
        )
        validation_attempts.extend(model_attempts)
        validation_rows.append(
            screen_row(candidate, result, model_attempts, baseline, spec)
        )
    validation = pd.DataFrame(validation_rows).rename(
        columns={
            "sigma": "validation_sigma",
            "log_likelihood": "validation_log_likelihood",
            "LR_boundary_p": "validation_LR_boundary_p",
            "converged": "validation_converged",
            "sigma_at_upper_bound": "validation_sigma_at_upper_bound",
            "screen_supported_raw_5pct": "validation_supported_raw_5pct",
        }
    )
    validation.to_csv(
        OUTPUTS / f"quadrature_validation_{validation_nodes}_nodes.csv", index=False
    )
    pd.DataFrame(validation_attempts).to_csv(
        OUTPUTS / f"optimization_attempts_Q{validation_nodes}.csv", index=False
    )
    stability = screening.merge(
        validation[
            [
                "model",
                "validation_sigma",
                "validation_log_likelihood",
                "validation_LR_boundary_p",
                "validation_converged",
                "validation_sigma_at_upper_bound",
                "validation_supported_raw_5pct",
            ]
        ],
        on="model",
        how="left",
    )
    stability["absolute_log_likelihood_difference"] = (
        stability["validation_log_likelihood"] - stability["log_likelihood"]
    ).abs()
    stability["absolute_p_value_difference"] = (
        stability["validation_LR_boundary_p"] - stability["LR_boundary_p"]
    ).abs()
    stability["screening_decision_stable"] = (
        stability["validation_supported_raw_5pct"]
        == stability["screen_supported_raw_5pct"]
    )
    stability["inferentially_stable"] = (
        stability["validation_converged"]
        & stability["screening_decision_stable"]
        & stability["absolute_p_value_difference"].lt(0.01)
    )
    stability["any_sigma_at_upper_bound"] = (
        stability["sigma_at_upper_bound"]
        | stability["validation_sigma_at_upper_bound"]
    )
    stability.to_csv(OUTPUTS / "quadrature_stability_comparison.csv", index=False)

    stability[
        [
            "site",
            "variable",
            "mean",
            "sigma",
            "LR_vs_fixed",
            "LR_boundary_p",
            "BH_FDR_q",
            "delta_AIC_vs_fixed",
            "validation_sigma",
            "validation_LR_boundary_p",
            "inferentially_stable",
            "any_sigma_at_upper_bound",
        ]
    ].to_csv(TABLES / "final_models_beta_heterogeneity_paper_table.csv", index=False)
    write_summary(baselines, screening, stability, spec)
    write_manuscript_note(baselines, screening, stability)

    reference_paths = [path for site in (1, 2) for path in reference_files(site)]
    manifest = {
        "analysis_spec": spec,
        "source_sha256": sha256(SOURCE),
        "reference_file_hashes": {
            repository_relative(path): sha256(path) for path in reference_paths
        },
        "script_sha256": sha256(Path(__file__)),
        "fixed_models_reproduced": int(baselines["reproduced"].sum()),
        "models_screened": len(screening),
        "models_converged": int(screening["converged"].sum()),
        "validation_models_converged": int(stability["validation_converged"].sum()),
        "inferentially_stable_models": int(stability["inferentially_stable"].sum()),
        "sigma_upper_bound_models": int(stability["any_sigma_at_upper_bound"].sum()),
        "supported_raw_at_5pct": int(screening["screen_supported_raw_5pct"].sum()),
        "supported_BH_FDR_at_5pct": int(screening["screen_supported_FDR_5pct"].sum()),
    }
    (OUTPUTS / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print("\nCompleted. Results written to", OUTPUTS)
    print(
        screening[
            [
                "site",
                "variable",
                "sigma",
                "LR_vs_fixed",
                "LR_boundary_p",
                "BH_FDR_q",
                "delta_AIC_vs_fixed",
                "converged",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
