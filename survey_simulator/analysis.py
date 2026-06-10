from __future__ import annotations

import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .figures import generate_figures
from .generator import GeneratedSurvey
from .utils import (
    alpha_if_item_deleted,
    alpha_interpretation,
    corrected_item_total_correlations,
    cronbach_alpha,
    ensure_output_dir,
    flatten_dimension_map,
    htmt_matrix,
    reliability_from_loadings,
    standardized_loadings,
)


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def _normality_flag(skew: float, kurt: float) -> str:
    if not (np.isfinite(skew) and np.isfinite(kurt)):
        return "Not computable"
    if abs(skew) <= 2 and abs(kurt) <= 7:
        return "Approx. normal"
    return "Non-normal (|skew|>2 or |kurtosis|>7)"


def _descriptive(data: pd.DataFrame, name_column: str) -> pd.DataFrame:
    result = data.agg(["mean", "std", "min", "max"]).T
    result.columns = ["Mean", "SD", "Min", "Max"]
    result["Skewness"] = data.skew()
    result["Kurtosis"] = data.kurt()
    result["Normality"] = [
        _normality_flag(s, k) for s, k in zip(result["Skewness"], result["Kurtosis"])
    ]
    return result.reset_index(names=name_column)


def _frequency(items: pd.DataFrame, points: int) -> pd.DataFrame:
    rows = []
    for item in items.columns:
        counts = items[item].value_counts().reindex(range(1, points + 1), fill_value=0)
        for option, count in counts.items():
            rows.append({
                "Item": item, "Response_Option": option,
                "Count": int(count), "Percentage": count / len(items) * 100,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reliability and validity
# ---------------------------------------------------------------------------
def _construct_loadings(items: pd.DataFrame, dimension_map: dict[str, list[str]]) -> dict[str, np.ndarray]:
    return {dim: standardized_loadings(items[cols]) for dim, cols in dimension_map.items()}


def _reliability_validity(
    survey: GeneratedSurvey, items: pd.DataFrame, loadings: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for dimension, columns in survey.dimension_map.items():
        alpha = cronbach_alpha(items[columns])
        composite, ave, _ = reliability_from_loadings(loadings[dimension])
        rows.append({
            "Construct": dimension,
            "Role": survey.dimension_roles[dimension],
            "N_Items": len(columns),
            "Cronbach_Alpha": alpha,
            "Composite_Reliability": composite,
            "AVE": ave,
            "Sqrt_AVE": np.sqrt(ave) if np.isfinite(ave) else np.nan,
            "Reliability": alpha_interpretation(alpha),
            "Convergent_Validity": (
                "Supported" if np.isfinite(ave) and ave >= 0.5 and np.isfinite(composite) and composite >= 0.7
                else "Not supported (AVE<0.5 or CR<0.7)"
            ),
        })
    overall_alpha = cronbach_alpha(items)
    rows.append({
        "Construct": "Total Scale", "Role": "Overall", "N_Items": items.shape[1],
        "Cronbach_Alpha": overall_alpha, "Composite_Reliability": np.nan, "AVE": np.nan,
        "Sqrt_AVE": np.nan, "Reliability": alpha_interpretation(overall_alpha),
        "Convergent_Validity": "n/a",
    })
    return pd.DataFrame(rows)


def _item_analysis(
    survey: GeneratedSurvey, items: pd.DataFrame, loadings: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for dimension, columns in survey.dimension_map.items():
        scale = items[columns]
        item_total = corrected_item_total_correlations(scale)
        alpha_deleted = alpha_if_item_deleted(scale)
        for position, column in enumerate(columns):
            loading = loadings[dimension][position]
            citc = item_total[column]
            rows.append({
                "Item": column,
                "Construct": dimension,
                "Std_Loading": loading,
                "Corrected_Item_Total_r": citc,
                "Alpha_if_Deleted": alpha_deleted[column],
                "Reverse_Scored": column in survey.reverse_items,
                "Recommendation": (
                    "Review (loading<0.50 or CITC<0.30)"
                    if (np.isfinite(loading) and abs(loading) < 0.5) or (np.isfinite(citc) and citc < 0.3)
                    else "Retain"
                ),
            })
    return pd.DataFrame(rows)


def _fornell_larcker(scores: pd.DataFrame, reliability: pd.DataFrame) -> pd.DataFrame:
    constructs = [c for c in scores.columns]
    corr = scores.corr()
    matrix = corr.copy()
    sqrt_ave = reliability.set_index("Construct")["Sqrt_AVE"]
    for construct in constructs:
        if construct in sqrt_ave.index:
            matrix.loc[construct, construct] = sqrt_ave[construct]
    out = matrix.reset_index(names="Construct")
    return out


def _harman_single_factor(items: pd.DataFrame) -> pd.DataFrame:
    try:
        from sklearn.decomposition import PCA

        standardized = (items - items.mean()) / items.std(ddof=0)
        pca = PCA().fit(standardized.dropna())
        first = pca.explained_variance_ratio_[0] * 100
        return pd.DataFrame([{
            "Test": "Harman's single-factor test",
            "Variance_Explained_by_First_Factor_%": first,
            "Threshold_%": 50.0,
            "Common_Method_Bias": "Not a serious concern" if first < 50 else "Potential concern (>50%)",
        }])
    except Exception as exc:  # pragma: no cover
        return pd.DataFrame([{"Test": "Harman's single-factor test", "Note": f"Skipped: {exc}"}])


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------
def _correlations(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    corr = scores.corr()
    p_values = pd.DataFrame(0.0, index=scores.columns, columns=scores.columns)
    for left in scores.columns:
        for right in scores.columns:
            if left != right:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p_values.loc[left, right] = stats.pearsonr(scores[left], scores[right]).pvalue
    return corr, p_values


def _correlation_table(scores: pd.DataFrame, reliability: pd.DataFrame) -> pd.DataFrame:
    corr, p_values = _correlations(scores)
    alpha_lookup = reliability.set_index("Construct")["Cronbach_Alpha"]
    rows = []
    for index, dimension in enumerate(scores.columns, start=1):
        row: dict[str, Any] = {
            "No.": index,
            "Construct": dimension,
            "Mean": scores[dimension].mean(),
            "SD": scores[dimension].std(),
            "Cronbach_Alpha": alpha_lookup.get(dimension, np.nan),
        }
        for other_index, other in enumerate(scores.columns, start=1):
            if other_index > index:
                row[str(other_index)] = ""
            elif other_index == index:
                row[str(other_index)] = "1"
            else:
                value = corr.loc[dimension, other]
                p = p_values.loc[dimension, other]
                stars = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
                row[str(other_index)] = f"{value:.3f}{stars}"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Exploratory factor analysis
# ---------------------------------------------------------------------------
def _kmo_and_bartlett(items: pd.DataFrame) -> tuple[float, float, float, float]:
    """Compute the overall KMO measure and Bartlett's test of sphericity directly.

    Implemented here (instead of via factor_analyzer) to stay compatible with
    recent scikit-learn versions that removed the ``force_all_finite`` argument.
    """
    data = items.apply(pd.to_numeric, errors="coerce").dropna()
    n, p = data.shape
    corr = np.corrcoef(data.to_numpy(), rowvar=False)
    inverse = np.linalg.pinv(corr)
    diag = np.sqrt(np.outer(np.diag(inverse), np.diag(inverse)))
    partial = -inverse / diag
    np.fill_diagonal(partial, 0.0)
    np.fill_diagonal(corr, 0.0)
    sum_sq_corr = np.sum(corr**2)
    sum_sq_partial = np.sum(partial**2)
    kmo = sum_sq_corr / (sum_sq_corr + sum_sq_partial) if (sum_sq_corr + sum_sq_partial) > 0 else float("nan")
    np.fill_diagonal(corr, 1.0)
    sign, logdet = np.linalg.slogdet(corr)
    chi_square = -(n - 1 - (2 * p + 5) / 6) * logdet if sign > 0 else float("nan")
    df = p * (p - 1) / 2
    p_value = float(stats.chi2.sf(chi_square, df)) if np.isfinite(chi_square) else float("nan")
    return float(kmo), float(chi_square), float(df), p_value


def _efa(items: pd.DataFrame, n_factors: int) -> tuple[dict[str, pd.DataFrame], str]:
    if len(items) < max(50, items.shape[1] * 2) or items.shape[1] < 3:
        return {}, "EFA skipped: sample size or item count below the recommended minimum."
    try:
        from factor_analyzer import FactorAnalyzer

        kmo, chi_square, bartlett_df, p_value = _kmo_and_bartlett(items)

        corr = np.corrcoef(items.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(), rowvar=False)
        original_eigenvalues = np.sort(np.linalg.eigvalsh(corr))[::-1]
        eigenvalues = pd.DataFrame({
            "Component": range(1, len(original_eigenvalues) + 1),
            "Eigenvalue": original_eigenvalues,
            "Proportion_Variance_%": original_eigenvalues / original_eigenvalues.sum() * 100,
            "Cumulative_Variance_%": np.cumsum(original_eigenvalues) / original_eigenvalues.sum() * 100,
        })

        count = min(n_factors, items.shape[1] - 1)
        analyzer = FactorAnalyzer(n_factors=count, rotation="varimax", method="minres")
        analyzer.fit(items)
        loadings = pd.DataFrame(
            analyzer.loadings_, index=items.columns,
            columns=[f"Factor_{i + 1}" for i in range(count)],
        ).reset_index(names="Item")
        variance = pd.DataFrame(
            analyzer.get_factor_variance(),
            index=["SS_Loadings", "Proportion_Variance", "Cumulative_Variance"],
            columns=[f"Factor_{i + 1}" for i in range(count)],
        ).reset_index(names="Metric")

        sampling = pd.DataFrame([{
            "KMO": kmo,
            "KMO_Interpretation": _kmo_label(kmo),
            "Bartlett_Chi_Square": chi_square,
            "Bartlett_df": bartlett_df,
            "Bartlett_p": p_value,
            "Sphericity": "Supported (p<0.05)" if p_value < 0.05 else "Not supported",
        }])
        tables = {
            "Sampling_Adequacy": sampling,
            "EFA_Eigenvalues": eigenvalues,
            "EFA_Variance_Explained": variance,
            "EFA_Factor_Loadings": loadings,
        }
        return tables, "EFA completed (principal-axis extraction, varimax rotation)."
    except Exception as exc:
        return {}, f"EFA skipped: {exc}"


def _kmo_label(kmo: float) -> str:
    if not np.isfinite(kmo):
        return "Not computable"
    if kmo >= 0.9:
        return "Marvelous"
    if kmo >= 0.8:
        return "Meritorious"
    if kmo >= 0.7:
        return "Middling"
    if kmo >= 0.6:
        return "Mediocre"
    return "Unacceptable (<0.60)"


# ---------------------------------------------------------------------------
# Confirmatory factor analysis (measurement model)
# ---------------------------------------------------------------------------
def _srmr(model: Any, items: pd.DataFrame) -> float:
    """Standardized root mean square residual on the correlation metric.

    semopy orders the implied covariance by ``model.vars['observed']`` which is
    not the input column order, so the observed matrix must be reordered to match.
    """
    try:
        order = list(model.vars["observed"])
        observed = items[order].cov().to_numpy()
        implied = model.calc_sigma()[0]
        obs_scale = np.sqrt(np.diag(observed))
        imp_scale = np.sqrt(np.diag(implied))
        observed_corr = observed / np.outer(obs_scale, obs_scale)
        implied_corr = implied / np.outer(imp_scale, imp_scale)
        upper = np.triu_indices_from(observed_corr)
        return float(np.sqrt(np.mean((observed_corr[upper] - implied_corr[upper]) ** 2)))
    except Exception:
        return float("nan")


def _fit_table(stats_row: pd.Series, srmr: float, chi2: float, dof: float) -> pd.DataFrame:
    ratio = chi2 / dof if dof else float("nan")
    spec = [
        ("Chi-square", chi2, "non-significant preferred", ""),
        ("df", dof, "", ""),
        ("Chi-square p-value", stats_row.get("chi2 p-value"), "> 0.05 preferred (sensitive to N)", ""),
        ("Chi-square / df", ratio, "< 3 good, < 5 acceptable", _flag(ratio, good=3, acceptable=5, lower=True)),
        ("CFI", stats_row.get("CFI"), "≥ 0.95 good, ≥ 0.90 acceptable", _flag(stats_row.get("CFI"), 0.95, 0.90)),
        ("TLI", stats_row.get("TLI"), "≥ 0.95 good, ≥ 0.90 acceptable", _flag(stats_row.get("TLI"), 0.95, 0.90)),
        ("RMSEA", stats_row.get("RMSEA"), "≤ 0.06 good, ≤ 0.08 acceptable", _flag(stats_row.get("RMSEA"), 0.06, 0.08, lower=True)),
        ("SRMR", srmr, "≤ 0.08 good", _flag(srmr, 0.08, 0.10, lower=True)),
    ]
    return pd.DataFrame(
        [{"Index": name, "Value": value, "Recommended": rule, "Assessment": flag} for name, value, rule, flag in spec]
    )


def _flag(value: float, good: float, acceptable: float, lower: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return ""
    if lower:
        if value <= good:
            return "Good"
        if value <= acceptable:
            return "Acceptable"
        return "Poor"
    if value >= good:
        return "Good"
    if value >= acceptable:
        return "Acceptable"
    return "Poor"


def _cfa(items: pd.DataFrame, dimension_map: dict[str, list[str]]) -> tuple[dict[str, pd.DataFrame], str]:
    usable = {dim: cols for dim, cols in dimension_map.items() if len(cols) >= 2}
    if len(usable) < 1 or len(items) < 50:
        return {}, "CFA skipped: each construct needs ≥2 items and sample size ≥50."
    try:
        import semopy

        description = "\n".join(f"{dim} =~ " + " + ".join(cols) for dim, cols in usable.items())
        model = semopy.Model(description)
        model.fit(items)
        fit_stats = semopy.calc_stats(model).iloc[0]
        srmr = _srmr(model, items)
        estimates = model.inspect(std_est=True)
        loadings = estimates[estimates["op"] == "~"].copy()
        loadings = loadings.rename(columns={"lval": "Item", "rval": "Construct",
                                            "Estimate": "Unstd_Loading", "Est. Std": "Std_Loading",
                                            "Std. Err": "SE", "p-value": "p"})
        loadings = loadings[["Item", "Construct", "Unstd_Loading", "Std_Loading", "SE", "p"]]
        loadings["Std_Loading"] = pd.to_numeric(loadings["Std_Loading"], errors="coerce")
        fit_table = _fit_table(fit_stats, srmr, float(fit_stats["chi2"]), float(fit_stats["DoF"]))
        return {"CFA_Fit_Indices": fit_table, "CFA_Standardized_Loadings": loadings}, "CFA completed (semopy, ML estimation)."
    except Exception as exc:
        return {}, f"CFA skipped: {exc}"


# ---------------------------------------------------------------------------
# Structural model (regression / mediation) via latent-variable SEM
# ---------------------------------------------------------------------------
def _structural_model(
    items: pd.DataFrame, dimension_map: dict[str, list[str]], roles: dict[str, str]
) -> tuple[dict[str, pd.DataFrame], str]:
    dependents = [d for d, r in roles.items() if "Dependent" in r]
    independents = [d for d, r in roles.items() if "Independent" in r]
    mediators = [d for d, r in roles.items() if "Mediator" in r]
    if not dependents or (not independents and not mediators):
        return {}, "Structural model not applicable (measurement-only design)."
    usable = {dim: cols for dim, cols in dimension_map.items() if len(cols) >= 2}
    if len(items) < 50 or any(d not in usable for d in dependents):
        return {}, "Structural SEM skipped: insufficient sample size or items per construct."
    try:
        import semopy

        dependent = dependents[0]
        measurement = "\n".join(f"{dim} =~ " + " + ".join(cols) for dim, cols in usable.items())
        structural_lines = []
        if mediators:  # mediation: IV -> M -> DV
            iv = independents[0]
            for mediator in mediators:
                structural_lines.append(f"{mediator} ~ {iv}")
            structural_lines.append(f"{dependent} ~ {iv} + " + " + ".join(mediators))
        else:  # multiple regression: all IVs -> DV
            structural_lines.append(f"{dependent} ~ " + " + ".join(independents))
        model = semopy.Model(measurement + "\n" + "\n".join(structural_lines))
        model.fit(items)
        fit_stats = semopy.calc_stats(model).iloc[0]
        srmr = _srmr(model, items)
        estimates = model.inspect(std_est=True)
        latents = set(usable)
        paths = estimates[(estimates["op"] == "~") & estimates["rval"].isin(latents) & estimates["lval"].isin(latents)].copy()
        paths = paths.rename(columns={"lval": "Outcome", "rval": "Predictor", "Estimate": "Unstd_Estimate",
                                      "Est. Std": "Std_Estimate", "Std. Err": "SE", "p-value": "p"})
        paths["Std_Estimate"] = pd.to_numeric(paths["Std_Estimate"], errors="coerce")
        paths["p"] = pd.to_numeric(paths["p"], errors="coerce")
        paths["Significance"] = paths["p"].apply(
            lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "" if np.isfinite(p) else "")
        paths = paths[["Outcome", "Predictor", "Unstd_Estimate", "Std_Estimate", "SE", "p", "Significance"]]
        fit_table = _fit_table(fit_stats, srmr, float(fit_stats["chi2"]), float(fit_stats["DoF"]))
        return {"Structural_Model_Fit": fit_table, "Structural_Path_Coefficients": paths}, "Structural SEM completed (latent variables, semopy)."
    except Exception as exc:
        return {}, f"Structural SEM skipped: {exc}"


# ---------------------------------------------------------------------------
# Manifest-variable regression with diagnostics
# ---------------------------------------------------------------------------
def _regression(scores: pd.DataFrame, roles: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    dependent = next((d for d, role in roles.items() if "Dependent" in role), None)
    if dependent is None:
        return pd.DataFrame(), pd.DataFrame(), "Regression skipped (no dependent variable defined)."
    independent = [d for d in scores.columns if d != dependent]
    if not independent:
        return pd.DataFrame(), pd.DataFrame(), "Regression skipped (no predictors)."
    try:
        import statsmodels.api as sm
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        design = sm.add_constant(scores[independent])
        model = sm.OLS(scores[dependent], design).fit()
        standardized = (scores[independent + [dependent]] - scores[independent + [dependent]].mean()) / scores[independent + [dependent]].std()
        std_model = sm.OLS(standardized[dependent], sm.add_constant(standardized[independent])).fit()
        vif = {independent[i]: variance_inflation_factor(design.values, i + 1) for i in range(len(independent))}
        coefficients = pd.DataFrame({
            "Predictor": model.params.index,
            "B": model.params.values,
            "SE": model.bse.values,
            "Beta": [np.nan] + list(std_model.params.values[1:]),
            "t": model.tvalues.values,
            "p": model.pvalues.values,
            "VIF": [np.nan] + [vif[name] for name in independent],
        })
        summary = pd.DataFrame([{
            "Dependent_Variable": dependent,
            "Predictors": ", ".join(independent),
            "R_Squared": model.rsquared,
            "Adjusted_R_Squared": model.rsquared_adj,
            "F": model.fvalue,
            "F_p_value": model.f_pvalue,
            "Durbin_Watson": sm.stats.durbin_watson(model.resid),
            "N": int(model.nobs),
        }])
        return coefficients, summary, "OLS regression completed with standardized betas and VIF."
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), f"Regression skipped: {exc}"


def _mediation(scores: pd.DataFrame, roles: dict[str, str]) -> tuple[pd.DataFrame, str]:
    independent = next((d for d, role in roles.items() if "Independent" in role), None)
    dependent = next((d for d, role in roles.items() if "Dependent" in role), None)
    mediators = [d for d, role in roles.items() if "Mediator" in role]
    if not independent or not dependent or not mediators:
        return pd.DataFrame(), "Mediation analysis not applicable for this design."
    try:
        import statsmodels.api as sm

        rows = []
        rng = np.random.default_rng(2026)
        n_boot = 1000
        total_model = sm.OLS(scores[dependent], sm.add_constant(scores[[independent]])).fit()
        total_effect = total_model.params[independent]
        for mediator in mediators:
            a_model = sm.OLS(scores[mediator], sm.add_constant(scores[[independent]])).fit()
            b_model = sm.OLS(scores[dependent], sm.add_constant(scores[[independent, mediator]])).fit()
            a, b = a_model.params[independent], b_model.params[mediator]
            indirect = a * b
            direct = b_model.params[independent]
            boot = np.empty(n_boot)
            for i in range(n_boot):
                index = rng.integers(0, len(scores), len(scores))
                sample = scores.iloc[index]
                a_boot = sm.OLS(sample[mediator], sm.add_constant(sample[[independent]])).fit().params[independent]
                b_boot = sm.OLS(sample[dependent], sm.add_constant(sample[[independent, mediator]])).fit().params[mediator]
                boot[i] = a_boot * b_boot
            low, high = np.percentile(boot, [2.5, 97.5])
            rows.append({
                "Independent": independent, "Mediator": mediator, "Dependent": dependent,
                "Path_a": a, "Path_b": b, "Indirect_Effect_ab": indirect,
                "Boot_SE": boot.std(ddof=1),
                "CI_Lower_2.5%": low, "CI_Upper_97.5%": high,
                "Direct_Effect_c_prime": direct, "Total_Effect_c": total_effect,
                "Prop_Mediated": indirect / total_effect if total_effect else np.nan,
                "Significant": "Yes" if low * high > 0 else "No",
            })
        note = f"Mediation completed (bias-corrected percentile bootstrap, {n_boot} resamples)."
        return pd.DataFrame(rows), note
    except Exception as exc:
        return pd.DataFrame(), f"Mediation skipped: {exc}"


def _age_group_tests(scores: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    data = scores.copy()
    try:
        data["Age_Group"] = pd.qcut(data["age"], q=min(3, data["age"].nunique()), duplicates="drop").astype(str)
    except ValueError:
        data["Age_Group"] = "All"
    rows = []
    groups = sorted(data["Age_Group"].unique())
    for dimension in dimensions:
        samples = [data.loc[data["Age_Group"] == group, dimension] for group in groups]
        if len(samples) == 2:
            result = stats.ttest_ind(*samples, equal_var=False)
            n1, n2 = len(samples[0]), len(samples[1])
            pooled = np.sqrt(((n1 - 1) * samples[0].var() + (n2 - 1) * samples[1].var()) / (n1 + n2 - 2))
            effect = (samples[0].mean() - samples[1].mean()) / pooled if pooled else np.nan
            test, effect_label = "Welch t-test", "Cohen's d"
        elif len(samples) >= 3:
            result = stats.f_oneway(*samples)
            grand = data[dimension].mean()
            ss_between = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
            ss_total = ((data[dimension] - grand) ** 2).sum()
            effect = ss_between / ss_total if ss_total else np.nan
            test, effect_label = "One-way ANOVA", "Eta-squared"
        else:
            continue
        rows.append({
            "Construct": dimension, "Test": test, "Statistic": result.statistic,
            "p": result.pvalue, "Effect_Size_Type": effect_label, "Effect_Size": effect,
            "N_Groups": len(samples),
            "Significant": "Yes" if result.pvalue < 0.05 else "No",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def analyze_survey(survey: GeneratedSurvey) -> dict[str, Any]:
    question_columns = [column for column in survey.scored.columns if column.startswith("Q")]
    items = survey.scored[question_columns]
    dimensions = list(survey.dimension_map)
    scores = survey.dimension_scores[dimensions]

    loadings = _construct_loadings(items, survey.dimension_map)
    reliability = _reliability_validity(survey, items, loadings)
    item_analysis = _item_analysis(survey, items, loadings)
    corr, corr_p = _correlations(scores)
    correlation_table = _correlation_table(scores, reliability)
    fornell = _fornell_larcker(scores, reliability)
    htmt = htmt_matrix(items, survey.dimension_map).reset_index(names="Construct")
    harman = _harman_single_factor(items)

    efa_tables, efa_note = _efa(items, survey.config.n_dimensions)
    cfa_tables, cfa_note = _cfa(items, survey.dimension_map)
    structural_tables, structural_note = _structural_model(items, survey.dimension_map, survey.dimension_roles)
    regression_coefficients, regression_summary, regression_note = _regression(scores, survey.dimension_roles)
    mediation, mediation_note = _mediation(scores, survey.dimension_roles)

    mapping = pd.DataFrame(flatten_dimension_map(survey.dimension_map), columns=["Item", "Construct"])
    mapping["Role"] = mapping["Construct"].map(survey.dimension_roles)
    mapping["Reverse_Scored"] = mapping["Item"].isin(survey.reverse_items)
    definitions = pd.DataFrame([
        {"Construct": d, "Role": r, "N_Items": len(survey.dimension_map[d]),
         "Items": ", ".join(survey.dimension_map[d])}
        for d, r in survey.dimension_roles.items()
    ])

    result: dict[str, Any] = {
        "Configuration": pd.DataFrame([asdict(survey.config)]),
        "Construct_Definitions": definitions,
        "Item_Construct_Map": mapping,
        "Item_Descriptives": _descriptive(items, "Item"),
        "Response_Frequencies": _frequency(items, survey.config.likert_points),
        "Construct_Descriptives": _descriptive(scores, "Construct"),
        "Reliability_Validity": reliability,
        "Item_Analysis": item_analysis,
        "Discriminant_Fornell_Larcker": fornell,
        "Discriminant_HTMT": htmt,
        "Common_Method_Bias": harman,
        "Construct_Correlations": correlation_table,
        "Correlation_Matrix": corr.reset_index(names="Construct"),
        "Correlation_P_Values": corr_p.reset_index(names="Construct"),
        "Age_Group_Comparison": _age_group_tests(survey.dimension_scores, dimensions),
    }
    result.update(efa_tables)
    result.update(cfa_tables)
    result.update(structural_tables)
    result["Regression_Summary"] = regression_summary
    result["Regression_Coefficients"] = regression_coefficients
    result["Mediation_Effects"] = mediation
    result["Quality_Validation"] = pd.DataFrame([
        {"Metric": "Target item homogeneity", "Value": survey.config.target_accuracy,
         "Note": "User setting (target average inter-item correlation)"},
        {"Metric": "Actual item homogeneity", "Value": survey.actual_accuracy, "Note": survey.calibration_note},
    ])
    result["Analysis_Notes"] = pd.DataFrame({
        "Analysis": ["Research model", "Calibration", "EFA", "CFA", "Structural SEM",
                     "Regression", "Mediation", "Data ethics"],
        "Message": [
            f"{survey.config.research_model}: constructs are latent measurement variables; roles define their position in the structural model.",
            survey.calibration_note, efa_note, cfa_note, structural_note,
            regression_note, mediation_note,
            "Synthetic data for pipeline testing, teaching and demonstration only. Do not report as real observations.",
        ],
    })
    return result


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------
# Order in which sheets appear in the Excel report (publication workflow order).
_SHEET_ORDER = [
    "Configuration", "Construct_Definitions", "Item_Construct_Map",
    "Item_Descriptives", "Response_Frequencies", "Construct_Descriptives",
    "Sampling_Adequacy", "EFA_Eigenvalues", "EFA_Variance_Explained", "EFA_Factor_Loadings",
    "Item_Analysis", "Reliability_Validity", "CFA_Fit_Indices", "CFA_Standardized_Loadings",
    "Discriminant_Fornell_Larcker", "Discriminant_HTMT", "Common_Method_Bias",
    "Construct_Correlations", "Correlation_Matrix", "Correlation_P_Values",
    "Structural_Model_Fit", "Structural_Path_Coefficients",
    "Regression_Summary", "Regression_Coefficients", "Mediation_Effects",
    "Age_Group_Comparison", "Quality_Validation", "Analysis_Notes",
]


def _ordered_tables(analysis: dict[str, Any]) -> list[tuple[str, pd.DataFrame]]:
    ordered = [(name, analysis[name]) for name in _SHEET_ORDER if name in analysis]
    extras = [(name, table) for name, table in analysis.items() if name not in _SHEET_ORDER]
    return [(n, t) for n, t in ordered + extras if isinstance(t, pd.DataFrame) and not t.empty]


def write_outputs(survey: GeneratedSurvey, analysis: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    output = ensure_output_dir(output_dir)
    paths = {
        "raw_csv": output / "simulated_survey_raw.csv",
        "scored_csv": output / "simulated_survey_scored.csv",
        "dimension_scores_csv": output / "dimension_scores.csv",
        "analysis_report": output / "survey_analysis_report.xlsx",
    }
    csv_options = {"index": False, "encoding": "utf-8-sig"}
    survey.raw.to_csv(paths["raw_csv"], **csv_options)
    survey.scored.to_csv(paths["scored_csv"], **csv_options)
    survey.dimension_scores.to_csv(paths["dimension_scores_csv"], **csv_options)

    figure_paths = generate_figures(survey, analysis, output)

    with pd.ExcelWriter(paths["analysis_report"], engine="openpyxl") as writer:
        for sheet_name, table in _ordered_tables(analysis):
            safe_name = sheet_name[:31]
            table.to_excel(writer, sheet_name=safe_name, index=False)
            worksheet = writer.book[safe_name]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.columns:
                width = min(max(len(str(cell.value or "")) for cell in column_cells) + 2, 50)
                worksheet.column_dimensions[column_cells[0].column_letter].width = width
        _write_figure_sheet(writer, figure_paths)

    paths.update({f"figure_{name}": path for name, path in figure_paths.items()})
    return paths


def _write_figure_sheet(writer: Any, figure_paths: dict[str, Path]) -> None:
    if not figure_paths:
        return
    try:
        from openpyxl.drawing.image import Image

        worksheet = writer.book.create_sheet("Figures")
        anchor_row = 1
        for name, path in figure_paths.items():
            worksheet.cell(row=anchor_row, column=1, value=name)
            image = Image(str(path))
            image.width = int(image.width * 0.6)
            image.height = int(image.height * 0.6)
            worksheet.add_image(image, f"A{anchor_row + 1}")
            anchor_row += 32
    except Exception:
        return
