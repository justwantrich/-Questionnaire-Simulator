from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from survey_simulator import SurveyConfig, analyze_survey, generate_survey, write_outputs


st.set_page_config(page_title="问卷数据模拟器 | Survey Data Simulator", layout="wide")
st.title("问卷数据模拟器 | Survey Data Simulator")
st.warning(
    "本工具仅生成合成数据，用于测试问卷设计、统计分析流程与教学演示，不能冒充真实调研数据。\n\n"
    "Synthetic data only. Do not present generated data as real research observations."
)

MODEL_OPTIONS = {
    "仅量表维度 / Measurement only": "measurement",
    "直接效应模型：自变量 → 因变量 / Regression model": "regression",
    "中介模型：自变量 → 中介变量 → 因变量 / Mediation model": "mediation",
}


def build_zip(paths: dict[str, Path]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths.values():
            archive.write(path, arcname=path.name)
    return buffer.getvalue()


def show_copyable_table(name: str, table: pd.DataFrame, key: str) -> None:
    st.subheader(name)
    st.dataframe(table, use_container_width=True, hide_index=True)
    left, right = st.columns([1, 1])
    left.download_button(
        "下载此表 CSV / Download table",
        table.to_csv(index=False, encoding="utf-8-sig"),
        file_name=f"{key}.csv",
        mime="text/csv",
        key=f"download_{key}",
    )
    with right.expander("复制表格文本 / Copyable TSV"):
        st.code(table.to_csv(index=False, sep="\t", float_format="%.4f"), language=None)


with st.sidebar:
    st.header("生成参数 / Settings")
    research_model_label = st.selectbox("研究模型 / Research model", list(MODEL_OPTIONS))
    research_model = MODEL_OPTIONS[research_model_label]
    minimum_dimensions = 3 if research_model == "mediation" else 2 if research_model == "regression" else 1
    n_samples = st.number_input("样本量 / Sample size", min_value=20, max_value=100000, value=300, step=10)
    n_questions = st.number_input("题目数量 / Number of items", min_value=2, max_value=300, value=30)
    n_dimensions = st.number_input(
        "维度数量 / Number of dimensions",
        min_value=minimum_dimensions,
        max_value=int(n_questions),
        value=max(minimum_dimensions, min(4, int(n_questions))),
    )
    likert_points = st.selectbox("Likert 量表 / Scale", [5, 7], format_func=lambda value: f"{value} 点 / points")
    target_accuracy = st.slider(
        "题目同质性（平均题间相关）/ Item homogeneity (avg inter-item r)",
        0.10, 0.95, 0.45, 0.01,
        help="真实量表通常为 0.30–0.50；过高会得到不真实的高 α。 / Realistic scales: 0.30–0.50.",
    )
    age_range = st.slider("年龄范围 / Age range", 10, 100, (18, 30))
    enable_reverse = st.checkbox("启用反向题 / Reverse items", value=True)
    reverse_items_ratio = st.slider("反向题比例 / Reverse ratio", 0.0, 0.5, 0.10, 0.01, disabled=not enable_reverse)
    outlier_ratio = st.slider("异常回答比例 / Outlier ratio", 0.0, 0.10, 0.02, 0.01)
    random_seed = st.number_input("随机种子 / Random seed", min_value=0, value=42)
    generate_clicked = st.button("生成并分析 / Generate & Analyze", type="primary", use_container_width=True)

with st.expander("维度与变量角色有什么区别？ / Dimensions vs. variable roles", expanded=True):
    st.markdown(
        """
**维度（Dimension）**是由若干题目共同测量的构念，例如“感知价值”“满意度”“购买意愿”。  
**变量角色（Role）**是构念在研究模型中的位置，例如自变量、因变量或中介变量。

- 选择 3 个维度并不自动意味着一定是“自变量、中介、因变量”。
- 如果只测试量表结构，选择“仅量表维度”，3 个维度就只是 3 个构念。
- 如果研究假设是 `X → M → Y`，选择“中介模型”，系统才会按自变量、中介变量、因变量生成结构关系并执行中介检验。
- 真实研究中应先依据理论提出模型和假设，再设计题目、收集真实样本和检验模型。

**Dimension** describes what a group of items measures. **Role** describes where that construct sits in the theoretical model.
"""
    )

with st.expander("样本量建议 / Sample-size guidance"):
    sample_guidance = pd.DataFrame([
        ["预测试 / Pilot test", "30–50", "检查题目理解、填写时间和初步信度 / Item clarity and preliminary reliability"],
        ["基础信度、描述统计 / Reliability & descriptive", "100–200", "适合初步分析；维度较多时应增加 / Increase for complex scales"],
        ["探索性因子分析 EFA", "至少题目数的 5–10 倍，通常 ≥200", "例如 30 题建议约 300 份 / 30 items: around 300"],
        ["回归与中介分析 / Regression & mediation", "通常 ≥200，建议 300–500", "效应越小、变量越多，所需样本越大 / Small effects need larger N"],
        ["正式论文 / Formal research", "优先进行功效分析 / Power analysis", "使用 G*Power 或基于预期效应量估计 / Estimate from expected effect size"],
    ], columns=["用途 / Purpose", "经验建议 / Rule of thumb", "说明 / Notes"])
    st.dataframe(sample_guidance, use_container_width=True, hide_index=True)
    st.caption("这些是经验建议，不替代正式功效分析。 / Rules of thumb do not replace statistical power analysis.")

if generate_clicked:
    config = SurveyConfig(
        n_samples=int(n_samples), n_questions=int(n_questions), likert_points=int(likert_points),
        n_dimensions=int(n_dimensions), target_accuracy=float(target_accuracy),
        age_min=int(age_range[0]), age_max=int(age_range[1]),
        reverse_items_ratio=float(reverse_items_ratio if enable_reverse else 0),
        outlier_ratio=float(outlier_ratio), random_seed=int(random_seed),
        research_model=research_model,
    )
    try:
        with st.spinner("正在生成并分析 / Generating and analyzing..."):
            survey = generate_survey(config)
            analysis = analyze_survey(survey)
            paths = write_outputs(survey, analysis, Path("output"))
            st.session_state["result"] = (survey, analysis, paths, build_zip(paths))
    except Exception as exc:
        st.exception(exc)

if "result" in st.session_state:
    survey, analysis, paths, zip_data = st.session_state["result"]
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("样本量 / N", survey.config.n_samples)
    metric2.metric("目标题间相关 / Target r", f"{survey.config.target_accuracy:.2f}")
    metric3.metric("实际题间相关 / Actual r", f"{survey.actual_accuracy:.2f}")
    metric4.metric("误差 ±0.05 / Within tolerance", "是 / Yes" if abs(survey.actual_accuracy - survey.config.target_accuracy) <= .05 else "否 / No")
    st.info(survey.calibration_note)

    def maybe_show(title: str, key: str, slug: str) -> None:
        table = analysis.get(key)
        if isinstance(table, pd.DataFrame) and not table.empty:
            show_copyable_table(title, table, slug)

    tabs = st.tabs([
        "模型与维度 / Model", "论文式统计表 / Publication tables", "效度与SEM / Validity & SEM",
        "图表 / Figures", "全部分析表 / All tables", "原始数据 / Raw data", "下载 / Downloads",
    ])
    with tabs[0]:
        show_copyable_table("Construct definitions, roles and items", analysis["Construct_Definitions"], "construct_definitions")
        st.markdown("**当前结构 / Current structure**")
        for dimension, role in survey.dimension_roles.items():
            st.write(f"- `{dimension}`: {role}")
    with tabs[1]:
        maybe_show("Table 1. Descriptive statistics by construct", "Construct_Descriptives", "table_1_descriptive")
        maybe_show("Table 2. Reliability and convergent validity", "Reliability_Validity", "table_2_reliability")
        maybe_show("Table 3. Construct correlations (with reliability on diagonal)", "Construct_Correlations", "table_3_correlations")
        maybe_show("Table 4. Item analysis (loadings, item-total r, alpha-if-deleted)", "Item_Analysis", "table_4_item_analysis")
        maybe_show("Table 5. Regression model summary", "Regression_Summary", "table_5_regression_summary")
        maybe_show("Table 6. Regression coefficients (standardized betas, VIF)", "Regression_Coefficients", "table_6_regression_coefficients")
        maybe_show("Table 7. Mediation effects (bootstrap)", "Mediation_Effects", "table_7_mediation")
    with tabs[2]:
        maybe_show("Sampling adequacy (KMO and Bartlett)", "Sampling_Adequacy", "sampling_adequacy")
        maybe_show("CFA fit indices (measurement model)", "CFA_Fit_Indices", "cfa_fit")
        maybe_show("CFA standardized loadings", "CFA_Standardized_Loadings", "cfa_loadings")
        maybe_show("Discriminant validity — Fornell-Larcker (sqrt AVE on diagonal)", "Discriminant_Fornell_Larcker", "fornell_larcker")
        maybe_show("Discriminant validity — HTMT ratios", "Discriminant_HTMT", "htmt")
        maybe_show("Common method bias — Harman's single-factor test", "Common_Method_Bias", "harman")
        maybe_show("Structural model fit", "Structural_Model_Fit", "structural_fit")
        maybe_show("Structural path coefficients (standardized)", "Structural_Path_Coefficients", "structural_paths")
    with tabs[3]:
        figure_titles = {
            "fig_correlation_heatmap": "Construct correlation heatmap",
            "fig_scree_plot": "Scree plot (EFA)",
            "fig_reliability_validity": "Reliability and convergent validity",
            "fig_cfa_loadings": "Standardized factor loadings (CFA)",
            "fig_structural_model": "Structural model path diagram",
        }
        shown = False
        for fig_key, fig_title in figure_titles.items():
            path = paths.get(f"figure_{fig_key}")
            if path and Path(path).exists():
                st.subheader(fig_title)
                st.image(str(path), use_container_width=True)
                shown = True
        if not shown:
            st.info("No figures available for this configuration.")
    with tabs[4]:
        table_names = [name for name, table in analysis.items() if isinstance(table, pd.DataFrame) and not table.empty]
        selected = st.selectbox("选择分析表 / Select analysis table", table_names)
        show_copyable_table(selected, analysis[selected], f"analysis_{selected}")
    with tabs[5]:
        st.subheader("原始模拟数据 / Raw synthetic data")
        st.dataframe(survey.raw.head(500), use_container_width=True, hide_index=True)
        st.subheader("计分后数据 / Scored data")
        st.dataframe(survey.scored.head(500), use_container_width=True, hide_index=True)
        st.subheader("维度得分 / Dimension scores")
        st.dataframe(survey.dimension_scores.head(500), use_container_width=True, hide_index=True)
    with tabs[6]:
        st.download_button("下载全部结果 ZIP / Download all", zip_data, file_name="survey_simulation_results.zip", mime="application/zip", type="primary")
        for label, key, mime in [
            ("原始数据 CSV / Raw CSV", "raw_csv", "text/csv"),
            ("计分后数据 CSV / Scored CSV", "scored_csv", "text/csv"),
            ("维度得分 CSV / Dimension scores CSV", "dimension_scores_csv", "text/csv"),
            ("完整 Excel 分析报告 / Full Excel report", "analysis_report", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ]:
            path = paths[key]
            st.download_button(label, path.read_bytes(), file_name=path.name, mime=mime)

st.divider()
st.markdown(
    """
### 原创与作者 / Original Work & Author

本产品由 **Dr.豆豆** 完成，为原创问卷数据模拟与统计分析工具。  
作者为人工智能博士，擅长时间序列预测，并不定时开源研究与开发工具。  
联系邮箱：[592236987zed@gmail.com](mailto:592236987zed@gmail.com)

This original product was developed by **Dr. Doudou**, an AI PhD specializing in time-series forecasting and occasional open-source research tools.
"""
)
