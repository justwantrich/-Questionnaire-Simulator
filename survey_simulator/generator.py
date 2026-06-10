from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .utils import mean_within_dimension_correlation, unique_qq_emails


@dataclass(frozen=True)
class SurveyConfig:
    n_samples: int = 300
    n_questions: int = 30
    likert_points: int = 5
    n_dimensions: int = 4
    # Target average inter-item correlation within a construct (item homogeneity).
    # Realistic scales sit around 0.30-0.50; higher values yield implausibly high alphas.
    target_accuracy: float = 0.45
    age_min: int = 18
    age_max: int = 30
    reverse_items_ratio: float = 0.10
    outlier_ratio: float = 0.02
    random_seed: int | None = 42
    research_model: str = "measurement"

    def validate(self) -> None:
        if self.n_samples < 20:
            raise ValueError("样本量至少为 20。")
        if self.n_questions < 2:
            raise ValueError("题目数量至少为 2。")
        if self.likert_points not in (5, 7):
            raise ValueError("Likert 量表仅支持 5 点或 7 点。")
        if self.n_dimensions < 1 or self.n_dimensions > self.n_questions:
            raise ValueError("维度数量必须在 1 到题目数量之间。")
        if not 0.10 <= self.target_accuracy <= 0.98:
            raise ValueError("目标准确率必须在 0.10 到 0.98 之间。")
        if self.age_min > self.age_max:
            raise ValueError("最小年龄不能大于最大年龄。")
        if not 0 <= self.reverse_items_ratio <= 0.5:
            raise ValueError("反向题比例必须在 0 到 0.5 之间。")
        if not 0 <= self.outlier_ratio <= 0.10:
            raise ValueError("异常回答比例必须在 0 到 0.10 之间。")
        if self.research_model not in {"measurement", "regression", "mediation"}:
            raise ValueError("研究模型类型无效。")
        if self.research_model == "regression" and self.n_dimensions < 2:
            raise ValueError("直接效应模型至少需要 2 个维度。")
        if self.research_model == "mediation" and self.n_dimensions < 3:
            raise ValueError("中介模型至少需要 3 个维度。")


@dataclass
class GeneratedSurvey:
    raw: pd.DataFrame
    scored: pd.DataFrame
    dimension_scores: pd.DataFrame
    dimension_map: dict[str, list[str]]
    dimension_roles: dict[str, str]
    reverse_items: list[str]
    actual_accuracy: float
    dimension_accuracy: dict[str, float]
    calibration_note: str
    config: SurveyConfig


def assign_dimensions(n_questions: int, n_dimensions: int) -> dict[str, list[str]]:
    mapping = {f"Dimension_{i + 1}": [] for i in range(n_dimensions)}
    sizes = [n_questions // n_dimensions] * n_dimensions
    for i in range(n_questions % n_dimensions):
        sizes[i] += 1
    question = 1
    for dimension, size in zip(mapping, sizes):
        mapping[dimension] = [f"Q{i}" for i in range(question, question + size)]
        question += size
    return mapping


def assign_dimension_roles(n_dimensions: int, research_model: str) -> dict[str, str]:
    dimensions = [f"Dimension_{i + 1}" for i in range(n_dimensions)]
    if research_model == "measurement":
        return {dimension: "Construct" for dimension in dimensions}
    if research_model == "regression":
        return {
            dimension: ("Dependent Variable" if i == n_dimensions - 1 else "Independent Variable")
            for i, dimension in enumerate(dimensions)
        }
    roles = {dimensions[0]: "Independent Variable"}
    for dimension in dimensions[1:-1]:
        roles[dimension] = "Mediator"
    roles[dimensions[-1]] = "Dependent Variable"
    return roles


def _generate_latent_scores(
    rng: np.random.Generator, n_samples: int, n_dimensions: int, research_model: str
) -> np.ndarray:
    common = rng.normal(size=(n_samples, 1))
    specific = rng.normal(size=(n_samples, n_dimensions))
    latent = 0.20 * common + np.sqrt(1 - 0.20**2) * specific
    if research_model == "regression":
        predictors = latent[:, :-1].mean(axis=1)
        latent[:, -1] = 0.55 * predictors + np.sqrt(1 - 0.55**2) * specific[:, -1]
    elif research_model == "mediation":
        independent = latent[:, 0].copy()
        for index in range(1, n_dimensions - 1):
            latent[:, index] = 0.60 * independent + 0.80 * specific[:, index]
        mediator_mean = latent[:, 1:-1].mean(axis=1)
        latent[:, -1] = 0.25 * independent + 0.55 * mediator_mean + 0.65 * specific[:, -1]
    return latent


def _continuous_to_likert(values: np.ndarray, points: int) -> np.ndarray:
    cut_points = norm.ppf(np.arange(1, points) / points)
    return np.digitize(values, cut_points).astype(int) + 1


def _build_scored_items(
    latent: np.ndarray,
    base_noise: np.ndarray,
    item_bias: np.ndarray,
    dimension_indices: np.ndarray,
    noise_scale: float,
    points: int,
    outlier_mask: np.ndarray,
    outlier_values: np.ndarray,
) -> pd.DataFrame:
    continuous = latent[:, dimension_indices] + noise_scale * base_noise + item_bias
    answers = _continuous_to_likert(continuous, points)
    answers[outlier_mask] = outlier_values[outlier_mask]
    return pd.DataFrame(answers, columns=[f"Q{i + 1}" for i in range(answers.shape[1])])


def generate_survey(config: SurveyConfig) -> GeneratedSurvey:
    config.validate()
    rng = np.random.default_rng(config.random_seed)
    dimension_map = assign_dimensions(config.n_questions, config.n_dimensions)
    dimension_roles = assign_dimension_roles(config.n_dimensions, config.research_model)
    dimension_indices = np.concatenate(
        [np.full(len(items), i) for i, items in enumerate(dimension_map.values())]
    )
    latent = _generate_latent_scores(
        rng, config.n_samples, config.n_dimensions, config.research_model
    )
    base_noise = rng.normal(size=(config.n_samples, config.n_questions))
    item_bias = rng.normal(0, 0.12, size=config.n_questions)
    outlier_mask = rng.random((config.n_samples, config.n_questions)) < config.outlier_ratio
    outlier_values = rng.integers(
        1, config.likert_points + 1, size=(config.n_samples, config.n_questions)
    )

    low, high = 0.01, 5.0
    best: tuple[float, pd.DataFrame, float, dict[str, float]] | None = None
    for _ in range(28):
        scale = (low + high) / 2
        candidate = _build_scored_items(
            latent, base_noise, item_bias, dimension_indices, scale,
            config.likert_points, outlier_mask, outlier_values,
        )
        actual, by_dimension = mean_within_dimension_correlation(candidate, dimension_map)
        error = abs(actual - config.target_accuracy) if np.isfinite(actual) else float("inf")
        if best is None or error < best[0]:
            best = (error, candidate, actual, by_dimension)
        if actual > config.target_accuracy:
            low = scale
        else:
            high = scale

    assert best is not None
    _, scored_items, actual_accuracy, dimension_accuracy = best
    n_reverse = round(config.n_questions * config.reverse_items_ratio)
    reverse_items = (
        sorted(rng.choice(scored_items.columns, size=n_reverse, replace=False).tolist(), key=lambda value: int(value[1:]))
        if n_reverse else []
    )
    raw_items = scored_items.copy()
    if reverse_items:
        raw_items[reverse_items] = config.likert_points + 1 - raw_items[reverse_items]

    demographics = pd.DataFrame({
        "respondent_id": np.arange(1, config.n_samples + 1),
        "age": rng.integers(config.age_min, config.age_max + 1, size=config.n_samples),
        "email": unique_qq_emails(rng, config.n_samples),
    })
    raw = pd.concat([demographics, raw_items], axis=1)
    scored = pd.concat([demographics, scored_items], axis=1)
    dimension_scores = demographics.copy()
    for dimension, items in dimension_map.items():
        dimension_scores[dimension] = scored_items[items].mean(axis=1)
    dimension_scores["Total_Score"] = scored_items.mean(axis=1)

    within_tolerance = abs(actual_accuracy - config.target_accuracy) <= 0.05
    note = (
        f"Actual average inter-item correlation = {actual_accuracy:.3f}; "
        f"target = {config.target_accuracy:.3f} "
        f"({'within' if within_tolerance else 'outside'} the ±0.05 tolerance band)."
    )
    return GeneratedSurvey(
        raw=raw,
        scored=scored,
        dimension_scores=dimension_scores,
        dimension_map=dimension_map,
        dimension_roles=dimension_roles,
        reverse_items=reverse_items,
        actual_accuracy=actual_accuracy,
        dimension_accuracy=dimension_accuracy,
        calibration_note=note,
        config=config,
    )
