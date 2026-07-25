"""
Cross-dataset analysis functions for the BIS Compliance Pipeline.

Merges certifications, complaints, and industrial output datasets to:
  - Compute certification density and complaint rates.
  - Calculate Pearson correlation between these metrics.
  - Identify compliance gap areas (high industrial output, low cert density).
"""
from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Return type alias for clarity
AnalysisResult = Tuple[pd.DataFrame, pd.DataFrame, float]


def run_cross_analysis(
    certs: pd.DataFrame,
    comps: pd.DataFrame,
    iip: pd.DataFrame,
) -> AnalysisResult:
    """
    Merge three datasets and compute compliance metrics.

    Algorithm:
        1. Aggregate each dataset at [state, master_category, year] granularity.
        2. Left-join on IIP (ensures all industrial records are present).
        3. Compute:
            - certification_density = cert_count / iip_index_value
            - complaint_rate        = complaint_count / iip_index_value
        4. Pearson correlation between density and complaint_rate.
        5. Identify compliance gaps: rows where iip > national avg AND density < national avg.

    Args:
        certs: Cleaned certifications DataFrame with columns
               [state, master_category, year].
        comps: Cleaned complaints DataFrame with columns
               [state, master_category, year].
        iip:   Cleaned industrial output DataFrame with columns
               [state, master_category, year, iip_index_value].

    Returns:
        Tuple of:
            - merged   (pd.DataFrame): Full merged frame with density/rate columns.
            - top_gaps (pd.DataFrame): Top-5 highest-risk compliance gap rows.
            - corr     (float):        Pearson r between density and complaint_rate.
                                       Returns 0.0 if computation fails.

    Raises:
        ValueError: If any required column is missing from the input DataFrames.
    """
    _validate_inputs(certs, comps, iip)

    logger.info("Running cross-dataset analysis …")

    cert_agg = (
        certs.groupby(["state", "master_category", "year"])
        .size()
        .reset_index(name="cert_count")
    )
    comp_agg = (
        comps.groupby(["state", "master_category", "year"])
        .size()
        .reset_index(name="complaint_count")
    )
    iip_agg = (
        iip.groupby(["state", "master_category", "year"])["iip_index_value"]
        .mean()
        .reset_index()
    )

    merged = pd.merge(iip_agg, cert_agg, on=["state", "master_category", "year"], how="left")
    merged = pd.merge(merged, comp_agg, on=["state", "master_category", "year"], how="left")
    merged["cert_count"]      = merged["cert_count"].fillna(0)
    merged["complaint_count"] = merged["complaint_count"].fillna(0)

    # Avoid division by zero
    safe_iip = merged["iip_index_value"].replace(0, 1)
    merged["certification_density"] = merged["cert_count"]      / safe_iip
    merged["complaint_rate"]        = merged["complaint_count"] / safe_iip

    try:
        corr = float(merged["certification_density"].corr(merged["complaint_rate"]))
        if pd.isna(corr):
            corr = 0.0
    except Exception as exc:  # pragma: no cover
        logger.warning("Correlation computation failed: %s", exc)
        corr = 0.0

    logger.info("Pearson correlation (density vs complaint_rate): %.4f", corr)

    nat_avg_density = merged["certification_density"].mean()
    nat_avg_iip     = merged["iip_index_value"].mean()

    gaps = merged[
        (merged["iip_index_value"] > nat_avg_iip)
        & (merged["certification_density"] < nat_avg_density)
    ].sort_values("iip_index_value", ascending=False)

    top_gaps = gaps[
        ["state", "master_category", "year", "iip_index_value", "certification_density"]
    ].head(5).copy()

    logger.info("Compliance gaps identified: %d rows", len(gaps))
    return merged, top_gaps, corr


# ── Private helpers ───────────────────────────────────────────────────────────

_REQUIRED: dict[str, list[str]] = {
    "certs": ["state", "master_category", "year"],
    "comps": ["state", "master_category", "year"],
    "iip":   ["state", "master_category", "year", "iip_index_value"],
}


def _validate_inputs(
    certs: pd.DataFrame, comps: pd.DataFrame, iip: pd.DataFrame
) -> None:
    """Raise ValueError if any required column is missing."""
    for name, df, required_cols in [
        ("certs", certs, _REQUIRED["certs"]),
        ("comps", comps, _REQUIRED["comps"]),
        ("iip",   iip,   _REQUIRED["iip"]),
    ]:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"DataFrame '{name}' is missing required columns: {missing}"
            )
