"""
Data loading and cleaning functions for the BIS data project.
Handles loading raw datasets, applying standardization, and saving cleaned versions.

Uses structured logging (not print) for production-ready output.
"""
from __future__ import annotations

import logging
import os

import pandas as pd

from .standardize import standardize_state, standardize_category

logger = logging.getLogger(__name__)


def _log_missing_values(df: pd.DataFrame, dataset_name: str) -> None:
    """Logs missing value counts for numeric columns at WARNING level."""
    numeric_cols = df.select_dtypes(include=["number"]).columns
    null_counts = df[numeric_cols].isnull().sum()
    total_missing = int(null_counts.sum())
    if total_missing > 0:
        logger.warning("[%s] %d missing numeric value(s) detected:", dataset_name, total_missing)
        for col in numeric_cols:
            if null_counts[col] > 0:
                logger.warning("  - %s: %d missing", col, null_counts[col])
    else:
        logger.info("[%s] No missing numeric values.", dataset_name)


def clean_certifications(raw_path: str, cleaned_path: str) -> pd.DataFrame:
    """
    Clean the certifications dataset.

    Steps:
        1. Drop exact duplicates.
        2. Fill missing categorical fields with 'Unknown'.
        3. Standardize state names and map sectors to master categories.
        4. Parse certification_date; derive year and quarter columns.
        5. Persist to cleaned_path and return the cleaned DataFrame.

    Args:
        raw_path:     Path to the raw CSV file.
        cleaned_path: Destination path for the cleaned CSV.

    Returns:
        Cleaned pd.DataFrame.

    Raises:
        FileNotFoundError: If raw_path does not exist.
    """
    logger.info("── Cleaning Certifications ─────────────────────────────")
    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    df = df.drop_duplicates()

    cat_cols = ["state", "sector", "product_category", "license_status"]
    df[cat_cols] = df[cat_cols].fillna("Unknown")
    _log_missing_values(df, "Certifications")

    df["state"] = df["state"].apply(standardize_state)
    df["master_category"] = df["sector"].apply(standardize_category)

    df["certification_date"] = pd.to_datetime(df["certification_date"], errors="coerce")
    df["year"] = df["certification_date"].dt.year
    df["quarter"] = df["certification_date"].dt.quarter

    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    df.to_csv(cleaned_path, index=False)

    logger.info(
        "Certifications: %d rows → %d rows | %d states | %d categories",
        initial_rows, len(df), df["state"].nunique(), df["master_category"].nunique(),
    )
    return df


def clean_complaints(raw_path: str, cleaned_path: str) -> pd.DataFrame:
    """
    Clean the consumer complaints dataset.

    Steps:
        1. Drop exact duplicates.
        2. Fill missing categorical fields with 'Unknown'.
        3. Standardize state names and map categories.
        4. Parse complaint_date; derive year and quarter columns.
        5. Persist to cleaned_path and return the cleaned DataFrame.

    Args:
        raw_path:     Path to the raw CSV file.
        cleaned_path: Destination path for the cleaned CSV.

    Returns:
        Cleaned pd.DataFrame.

    Raises:
        FileNotFoundError: If raw_path does not exist.
    """
    logger.info("── Cleaning Complaints ─────────────────────────────────")
    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    df = df.drop_duplicates()

    cat_cols = ["state", "product_category", "complaint_type", "resolution_status"]
    df[cat_cols] = df[cat_cols].fillna("Unknown")
    _log_missing_values(df, "Complaints")

    df["state"] = df["state"].apply(standardize_state)
    df["master_category"] = df["product_category"].apply(standardize_category)

    df["complaint_date"] = pd.to_datetime(df["complaint_date"], errors="coerce")
    df["year"] = df["complaint_date"].dt.year
    df["quarter"] = df["complaint_date"].dt.quarter

    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    df.to_csv(cleaned_path, index=False)

    logger.info(
        "Complaints: %d rows → %d rows | %d states | %d categories",
        initial_rows, len(df), df["state"].nunique(), df["master_category"].nunique(),
    )
    return df


def clean_industrial_output(raw_path: str, cleaned_path: str) -> pd.DataFrame:
    """
    Clean the industrial output (IIP) dataset.

    Steps:
        1. Drop exact duplicates.
        2. Fill missing categorical fields with 'Unknown'.
        3. Standardize state names and map sectors to master categories.
        4. Derive quarter from year + month.
        5. Persist to cleaned_path and return the cleaned DataFrame.

    Args:
        raw_path:     Path to the raw CSV file.
        cleaned_path: Destination path for the cleaned CSV.

    Returns:
        Cleaned pd.DataFrame.

    Raises:
        FileNotFoundError: If raw_path does not exist.
    """
    logger.info("── Cleaning Industrial Output ───────────────────────────")
    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    df = df.drop_duplicates()

    cat_cols = ["state", "sector"]
    df[cat_cols] = df[cat_cols].fillna("Unknown")
    _log_missing_values(df, "Industrial Output")

    df["state"] = df["state"].apply(standardize_state)
    df["master_category"] = df["sector"].apply(standardize_category)

    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" + df["month"].astype(str) + "-01"
    )
    df["quarter"] = df["date"].dt.quarter
    df = df.drop(columns=["date"])

    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    df.to_csv(cleaned_path, index=False)

    logger.info(
        "Industrial Output: %d rows → %d rows | %d states | %d categories",
        initial_rows, len(df), df["state"].nunique(), df["master_category"].nunique(),
    )
    return df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    clean_certifications("data/raw/certifications.csv", "data/cleaned/certifications.csv")
    clean_complaints("data/raw/complaints.csv", "data/cleaned/complaints.csv")
    clean_industrial_output("data/raw/industrial_output.csv", "data/cleaned/industrial_output.csv")
