"""Synthetic questionnaire data generator and analysis toolkit."""

from ._compat import install_factor_analyzer_patch

install_factor_analyzer_patch()

from .generator import SurveyConfig, generate_survey
from .analysis import analyze_survey, write_outputs
from .figures import generate_figures

__all__ = ["SurveyConfig", "generate_survey", "analyze_survey", "write_outputs", "generate_figures"]
