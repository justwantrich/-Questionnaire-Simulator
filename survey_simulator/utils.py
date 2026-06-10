from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


QQ_EMAIL_PATTERN = re.compile(r"^\d{8,14}@qq\.com$")


def cronbach_alpha(items: pd.DataFrame) -> float:
    clean = items.apply(pd.to_numeric, errors="coerce").dropna()
    k = clean.shape[1]
    if k < 2 or len(clean) < 2:
        return float("nan")
    item_variances = clean.var(axis=0, ddof=1).sum()
    total_variance = clean.sum(axis=1).var(ddof=1)
    if total_variance <= 0:
        return float("nan")
    return float(k / (k - 1) * (1 - item_variances / total_variance))


def mean_within_dimension_correlation(
    scored: pd.DataFrame, dimension_map: dict[str, list[str]]
) -> tuple[float, dict[str, float]]:
    by_dimension: dict[str, float] = {}
    all_correlations: list[float] = []
    for dimension, columns in dimension_map.items():
        if len(columns) < 2:
            by_dimension[dimension] = float("nan")
            continue
        corr = scored[columns].corr().to_numpy()
        values = corr[np.triu_indices_from(corr, k=1)]
        values = values[np.isfinite(values)]
        by_dimension[dimension] = float(values.mean()) if len(values) else float("nan")
        all_correlations.extend(values.tolist())
    overall = float(np.mean(all_correlations)) if all_correlations else float("nan")
    return overall, by_dimension


def corrected_item_total_correlations(items: pd.DataFrame) -> pd.Series:
    """Correlation of each item with the sum of the *remaining* items in its scale."""
    clean = items.apply(pd.to_numeric, errors="coerce")
    result = {}
    for column in clean.columns:
        rest = clean.drop(columns=column).sum(axis=1)
        result[column] = clean[column].corr(rest)
    return pd.Series(result)


def alpha_if_item_deleted(items: pd.DataFrame) -> pd.Series:
    """Cronbach's alpha for the scale recomputed after dropping each item in turn."""
    clean = items.apply(pd.to_numeric, errors="coerce")
    result = {}
    for column in clean.columns:
        result[column] = cronbach_alpha(clean.drop(columns=column))
    return pd.Series(result)


def reliability_from_loadings(loadings: np.ndarray) -> tuple[float, float, float]:
    """Composite reliability (omega), AVE and average loading from standardized loadings.

    CR/omega = (sum lambda)^2 / [(sum lambda)^2 + sum(1 - lambda^2)]
    AVE      = mean(lambda^2)
    """
    lam = np.asarray(loadings, dtype=float)
    lam = lam[np.isfinite(lam)]
    if lam.size == 0:
        return float("nan"), float("nan"), float("nan")
    sum_lambda_sq = lam.sum() ** 2
    residual = (1 - lam**2).sum()
    composite = sum_lambda_sq / (sum_lambda_sq + residual) if (sum_lambda_sq + residual) > 0 else float("nan")
    ave = float(np.mean(lam**2))
    return float(composite), ave, float(np.mean(lam))


def standardized_loadings(items: pd.DataFrame) -> np.ndarray:
    """Single-factor standardized loadings for one construct (robust, always defined)."""
    clean = items.apply(pd.to_numeric, errors="coerce").dropna()
    if clean.shape[1] < 2 or len(clean) < clean.shape[1]:
        return np.full(items.shape[1], np.nan)
    try:
        from factor_analyzer import FactorAnalyzer

        analyzer = FactorAnalyzer(n_factors=1, rotation=None, method="minres")
        analyzer.fit(clean)
        return analyzer.loadings_[:, 0]
    except Exception:
        # Fall back to first principal component direction (standardized).
        standardized = (clean - clean.mean()) / clean.std(ddof=0)
        _, _, vt = np.linalg.svd(standardized.to_numpy(), full_matrices=False)
        component = vt[0]
        scores = standardized.to_numpy() @ component
        return np.array([np.corrcoef(standardized[col], scores)[0, 1] for col in clean.columns])


def htmt_matrix(items: pd.DataFrame, dimension_map: dict[str, list[str]]) -> pd.DataFrame:
    """Heterotrait-monotrait ratio of correlations for every construct pair."""
    constructs = list(dimension_map)
    result = pd.DataFrame(np.nan, index=constructs, columns=constructs)
    corr = items.corr().abs()
    for left in constructs:
        for right in constructs:
            if left == right:
                continue
            cols_l, cols_r = dimension_map[left], dimension_map[right]
            hetero = corr.loc[cols_l, cols_r].to_numpy()
            mono_l = corr.loc[cols_l, cols_l].to_numpy()
            mono_r = corr.loc[cols_r, cols_r].to_numpy()
            mono_l = mono_l[np.triu_indices_from(mono_l, k=1)]
            mono_r = mono_r[np.triu_indices_from(mono_r, k=1)]
            denominator = np.sqrt(mono_l.mean() * mono_r.mean()) if mono_l.size and mono_r.size else np.nan
            result.loc[left, right] = hetero.mean() / denominator if denominator and np.isfinite(denominator) else np.nan
    return result


def alpha_interpretation(alpha: float) -> str:
    if not np.isfinite(alpha):
        return "Not computable"
    if alpha >= 0.95:
        return "Excessive; check item redundancy"
    if alpha >= 0.9:
        return "Excellent"
    if alpha >= 0.8:
        return "Good"
    if alpha >= 0.7:
        return "Acceptable"
    if alpha >= 0.6:
        return "Questionable"
    return "Poor (below 0.70 threshold)"


def ensure_output_dir(path: str | Path) -> Path:
    output = Path(path).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


def unique_qq_emails(rng: np.random.Generator, count: int) -> list[str]:
    emails: list[str] = []
    seen: set[str] = set()
    while len(emails) < count:
        length = int(rng.integers(8, 15))
        first = str(int(rng.integers(1, 10)))
        rest = "".join(map(str, rng.integers(0, 10, size=length - 1)))
        email = f"{first}{rest}@qq.com"
        if email not in seen:
            seen.add(email)
            emails.append(email)
    return emails


def flatten_dimension_map(dimension_map: dict[str, list[str]]) -> Iterable[tuple[str, str]]:
    for dimension, items in dimension_map.items():
        for item in items:
            yield item, dimension
