"""
BIS Compliance Pipeline — src package public API.

Exposes the three core functions used by app.py and notebooks
so consumers can import directly from `src` instead of submodules:

    from src import run_cross_analysis, clean_certifications

Modules:
    standardize  — State/category name normalization.
    data_loader  — Raw → cleaned CSV pipeline.
    analysis     — Cross-dataset metrics & compliance gap detection.
"""
from .analysis import run_cross_analysis, AnalysisResult
from .data_loader import (
    clean_certifications,
    clean_complaints,
    clean_industrial_output,
)
from .standardize import standardize_state, standardize_category

__all__ = [
    "run_cross_analysis",
    "AnalysisResult",
    "clean_certifications",
    "clean_complaints",
    "clean_industrial_output",
    "standardize_state",
    "standardize_category",
]
