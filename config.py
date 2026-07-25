"""
config.py — Centralized configuration for the BIS Compliance Pipeline.
All paths, constants, and tuneable parameters live here.
Import this module anywhere in the project to avoid hardcoded strings.
"""
from pathlib import Path

# ── Project Root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent

# ── Data Paths ────────────────────────────────────────────────────────────────
class Paths:
    RAW_DIR        = ROOT / "data" / "raw"
    CLEANED_DIR    = ROOT / "data" / "cleaned"
    NOTEBOOKS_DIR  = ROOT / "notebooks"

    RAW_CERTS      = RAW_DIR    / "certifications.csv"
    RAW_COMPS      = RAW_DIR    / "complaints.csv"
    RAW_IIP        = RAW_DIR    / "industrial_output.csv"

    CLEAN_CERTS    = CLEANED_DIR / "certifications.csv"
    CLEAN_COMPS    = CLEANED_DIR / "complaints.csv"
    CLEAN_IIP      = CLEANED_DIR / "industrial_output.csv"

    GEOJSON_URL    = "https://raw.githubusercontent.com/geohacker/india/master/state/india_state.geojson"
    DATAGOV_BASE   = "https://api.data.gov.in/resource"

# ── ML Hyperparameters ────────────────────────────────────────────────────────
class ModelConfig:
    RF_N_ESTIMATORS  = 100
    RF_MAX_DEPTH     = 8
    RF_CLASS_WEIGHT  = "balanced"
    RF_RANDOM_STATE  = 42
    TEST_SIZE        = 0.2
    PROPHET_PERIODS  = 2
    PROPHET_FREQ     = "YE"

# ── Data Generation ───────────────────────────────────────────────────────────
class DataConfig:
    NUM_CERTS        = 8_000
    NUM_COMPLAINTS   = 12_000
    YEAR_START       = 2015
    YEAR_END         = 2025
    RANDOM_SEED      = 42
    ACTIVE_RATIO     = 0.75   # proportion of active vs expired licenses
    RESOLVED_RATIO   = 0.70   # proportion of resolved complaints

# ── Logging ───────────────────────────────────────────────────────────────────
import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

def get_logger(name: str) -> logging.Logger:
    """Returns a consistently configured logger for any module."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger
