"""Publication-quality figures (English only) for the survey analysis report."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

_BLUE = "#2C6FB5"
_GREY = "#9AA5B1"
_GREEN = "#2E8B57"
_RED = "#C0392B"


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def _correlation_heatmap(corr: pd.DataFrame, path: Path) -> Path:
    labels = list(corr.columns)
    data = corr.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(0.9 * len(labels) + 2.5, 0.9 * len(labels) + 2))
    image = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = data[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.6 else "black", fontsize=9)
    ax.set_title("Construct Correlation Matrix")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    return _save(fig, path)


def _scree_plot(eigenvalues: pd.DataFrame, path: Path) -> Path:
    values = eigenvalues["Eigenvalue"].to_numpy(dtype=float)
    x = np.arange(1, len(values) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, values, marker="o", color=_BLUE, linewidth=1.8, markersize=5)
    ax.axhline(1.0, color=_RED, linestyle="--", linewidth=1.2, label="Kaiser criterion (eigenvalue = 1)")
    retained = int((values >= 1).sum())
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title(f"Scree Plot (components with eigenvalue ≥ 1: {retained})")
    ax.set_xticks(x[:: max(1, len(x) // 15)])
    ax.legend(frameon=False)
    return _save(fig, path)


def _reliability_validity_bars(table: pd.DataFrame, path: Path) -> Path:
    table = table[pd.to_numeric(table["AVE"], errors="coerce").notna()].reset_index(drop=True)
    constructs = table["Construct"].tolist()
    metrics = [
        ("Cronbach_Alpha", "Cronbach's α", 0.70),
        ("Composite_Reliability", "CR (ω)", 0.70),
        ("AVE", "AVE", 0.50),
    ]
    x = np.arange(len(constructs))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(7, 1.5 * len(constructs) + 3), 4.6))
    colors = [_BLUE, "#5B9BD5", _GREEN]
    for offset, (column, label, threshold) in enumerate(metrics):
        values = pd.to_numeric(table[column], errors="coerce").to_numpy()
        ax.bar(x + (offset - 1) * width, values, width, label=label, color=colors[offset])
    ax.axhline(0.70, color=_GREY, linestyle="--", linewidth=1, label="Reliability threshold 0.70")
    ax.axhline(0.50, color=_RED, linestyle=":", linewidth=1, label="AVE threshold 0.50")
    ax.set_xticks(x)
    ax.set_xticklabels(constructs, rotation=20, ha="right")
    ax.set_ylabel("Value")
    ax.set_ylim(0, 1.05)
    ax.set_title("Reliability and Convergent Validity by Construct")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    return _save(fig, path)


def _loadings_plot(loadings: pd.DataFrame, path: Path) -> Path:
    data = loadings.sort_values(["Construct", "Item"]).reset_index(drop=True)
    construct_codes = pd.Categorical(data["Construct"]).codes
    palette = plt.cm.tab10(np.linspace(0, 1, max(construct_codes) + 1))
    colors = [palette[c] for c in construct_codes]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.28 * len(data) + 1)))
    y = np.arange(len(data))
    ax.barh(y, data["Std_Loading"].to_numpy(dtype=float), color=colors)
    ax.axvline(0.70, color=_GREEN, linestyle="--", linewidth=1, label="Good (≥ 0.70)")
    ax.axvline(0.50, color=_RED, linestyle=":", linewidth=1, label="Minimum (≥ 0.50)")
    ax.set_yticks(y)
    ax.set_yticklabels(data["Item"])
    ax.invert_yaxis()
    ax.set_xlabel("Standardized loading")
    ax.set_xlim(0, 1.0)
    ax.set_title("Standardized Factor Loadings (CFA)")
    handles = [plt.Line2D([0], [0], color=palette[i], lw=6, label=name)
               for i, name in enumerate(pd.Categorical(data["Construct"]).categories)]
    handles += [plt.Line2D([0], [0], color=_GREEN, ls="--", label="Good (≥ 0.70)"),
                plt.Line2D([0], [0], color=_RED, ls=":", label="Minimum (≥ 0.50)")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    return _save(fig, path)


def _structural_diagram(paths_table: pd.DataFrame, roles: dict[str, str], path: Path) -> Path:
    """Lightweight path diagram with standardized coefficients."""
    independents = [d for d, r in roles.items() if "Independent" in r]
    mediators = [d for d, r in roles.items() if "Mediator" in r]
    dependents = [d for d, r in roles.items() if "Dependent" in r]
    coords: dict[str, tuple[float, float]] = {}
    for i, node in enumerate(independents):
        coords[node] = (0.1, (i + 1) / (len(independents) + 1))
    for i, node in enumerate(mediators):
        coords[node] = (0.5, (i + 1) / (len(mediators) + 1))
    for i, node in enumerate(dependents):
        coords[node] = (0.9, (i + 1) / (len(dependents) + 1))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box_w, box_h = 0.18, 0.12
    for node, (x, y) in coords.items():
        ax.add_patch(Rectangle((x - box_w / 2, y - box_h / 2), box_w, box_h,
                               facecolor="#EaF1Fb", edgecolor=_BLUE, linewidth=1.5))
        ax.text(x, y, node.replace("_", " "), ha="center", va="center", fontsize=9)

    def _xy(name: str) -> tuple[float, float]:
        return coords.get(name, (0.5, 0.5))

    for _, row in paths_table.iterrows():
        target, source = row["Outcome"], row["Predictor"]
        if source not in coords or target not in coords:
            continue
        x1, y1 = _xy(source)
        x2, y2 = _xy(target)
        sig = str(row.get("Significance", "")).strip()
        coef = row["Std_Estimate"]
        color = _GREEN if sig else _GREY
        long_edge = abs(x2 - x1) > 0.45  # skips a layer (e.g. direct IV -> DV effect)
        if long_edge:
            start = (x1 + box_w / 2, y1 - box_h / 2)
            end = (x2 - box_w / 2, y2 - box_h / 2)
            rad, label_y, va = -0.32, min(y1, y2) - 0.22, "top"
        else:
            start = (x1 + box_w / 2, y1)
            end = (x2 - box_w / 2, y2)
            rad, label_y, va = 0.08, (y1 + y2) / 2 + 0.04, "bottom"
        arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                color=color, linewidth=1.8,
                                connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arrow)
        label = f"{coef:.2f}{sig}" + (" (direct)" if long_edge else "")
        ax.text((x1 + x2) / 2, label_y, label, ha="center", va=va, fontsize=9, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_title("Structural Model: Standardized Path Coefficients", fontweight="bold")
    return _save(fig, path)


def generate_figures(survey: Any, analysis: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Render all available figures; never raise, skip individual figures on error."""
    figure_dir = Path(output_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    builders = []
    if "Correlation_Matrix" in analysis and not analysis["Correlation_Matrix"].empty:
        corr = analysis["Correlation_Matrix"].set_index(analysis["Correlation_Matrix"].columns[0])
        builders.append(("fig_correlation_heatmap", lambda p, c=corr: _correlation_heatmap(c, p)))
    if "EFA_Eigenvalues" in analysis and not analysis["EFA_Eigenvalues"].empty:
        builders.append(("fig_scree_plot", lambda p: _scree_plot(analysis["EFA_Eigenvalues"], p)))
    if "Reliability_Validity" in analysis and not analysis["Reliability_Validity"].empty:
        builders.append(("fig_reliability_validity", lambda p: _reliability_validity_bars(analysis["Reliability_Validity"], p)))
    if "CFA_Standardized_Loadings" in analysis and not analysis["CFA_Standardized_Loadings"].empty:
        builders.append(("fig_cfa_loadings", lambda p: _loadings_plot(analysis["CFA_Standardized_Loadings"], p)))
    if "Structural_Path_Coefficients" in analysis and not analysis["Structural_Path_Coefficients"].empty:
        builders.append(("fig_structural_model",
                         lambda p: _structural_diagram(analysis["Structural_Path_Coefficients"], survey.dimension_roles, p)))

    for name, builder in builders:
        try:
            paths[name] = builder(figure_dir / f"{name}.png")
        except Exception:
            continue
    return paths
