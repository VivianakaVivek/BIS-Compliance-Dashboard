"""
Standardization mappings for the BIS data project.
Provides typed functions to normalize state names and product categories.

Bugs fixed vs original:
  - Removed unreachable key "delhi " (trailing space stripped before lookup).
  - Resolved contradictory "delhi" -> "NCT of Delhi" vs "delhi " -> "Delhi" mappings.
  - Added return-type annotations throughout.
"""
from __future__ import annotations

# ── State Name Mapping ────────────────────────────────────────────────────────
# Keys are always lowercased+stripped (matching how standardize_state processes input).
STATE_MAPPING: dict[str, str] = {
    # Legacy / messy variants
    "orissa":                    "Odisha",
    "pondicherry":               "Puducherry",
    "puducherry":                "Puducherry",
    "delhi":                     "NCT of Delhi",
    "nct of delhi":              "NCT of Delhi",
    # Canonical lower-case → Title-case (handles API inconsistencies)
    "maharashtra":               "Maharashtra",
    "gujarat":                   "Gujarat",
    "tamil nadu":                "Tamil Nadu",
    "karnataka":                 "Karnataka",
    "uttar pradesh":             "Uttar Pradesh",
    "west bengal":               "West Bengal",
    "telangana":                 "Telangana",
    "haryana":                   "Haryana",
    "rajasthan":                 "Rajasthan",
    "kerala":                    "Kerala",
    "punjab":                    "Punjab",
    "bihar":                     "Bihar",
    "assam":                     "Assam",
    "odisha":                    "Odisha",
    "andaman & nicobar island":  "Andaman & Nicobar Island",
    "andhra pradesh":            "Andhra Pradesh",
    "arunachal pradesh":         "Arunachal Pradesh",
    "chandigarh":                "Chandigarh",
    "chhattisgarh":              "Chhattisgarh",
    "dadara & nagar havelli":    "Dadara & Nagar Havelli",
    "daman & diu":               "Daman & Diu",
    "goa":                       "Goa",
    "himachal pradesh":          "Himachal Pradesh",
    "jammu & kashmir":           "Jammu & Kashmir",
    "jharkhand":                 "Jharkhand",
    "ladakh":                    "Ladakh",
    "lakshadweep":               "Lakshadweep",
    "madhya pradesh":            "Madhya Pradesh",
    "manipur":                   "Manipur",
    "meghalaya":                 "Meghalaya",
    "mizoram":                   "Mizoram",
    "nagaland":                  "Nagaland",
    "sikkim":                    "Sikkim",
    "tripura":                   "Tripura",
    "uttarakhand":               "Uttarakhand",
}

# ── Category Mapping ──────────────────────────────────────────────────────────
CATEGORY_MAPPING: dict[str, str] = {
    "electronics":              "Electronics",
    "electronic items":         "Electronics",
    "consumer tech":            "Electronics",
    "consumer electronics":     "Electronics",
    "electrical equipment":     "Electrical Equipment",
    "electricals":              "Electrical Equipment",
    "automotive":               "Automotive",
    "auto parts":               "Automotive",
    "food & beverage":          "Food & Beverage",
    "foods":                    "Food & Beverage",
    "textiles":                 "Textiles",
    "clothes":                  "Textiles",
    "construction materials":   "Construction Materials",
    "building materials":       "Construction Materials",
    "chemicals":                "Chemicals",
    "chemical products":        "Chemicals",
    "pharmaceuticals":          "Pharmaceuticals",
    "medicines":                "Pharmaceuticals",
    "household goods":          "Household Goods",
    "home goods":               "Household Goods",
}


def standardize_state(state_name: object) -> str:
    """
    Normalize a raw state name string.

    Strips whitespace, lowercases, and looks up STATE_MAPPING.
    Falls back to title-casing the original input on miss.

    Args:
        state_name: Raw state name (any type; non-strings return "Unknown").

    Returns:
        Canonical state name string.
    """
    if not isinstance(state_name, str):
        return "Unknown"
    cleaned = state_name.strip().lower()
    if not cleaned:
        return "Unknown"
    return STATE_MAPPING.get(cleaned, state_name.strip().title())


def standardize_category(category_name: object) -> str:
    """
    Normalize a raw product category or sector string.

    Tries exact match first, then substring match for compound names
    (e.g. "Electronics Product 1" → "Electronics").

    Args:
        category_name: Raw category name (any type; non-strings return "Unknown").

    Returns:
        Master category string.
    """
    if not isinstance(category_name, str):
        return "Unknown"
    cleaned = category_name.strip().lower()
    if not cleaned:
        return "Unknown"
    # 1. Exact match
    if cleaned in CATEGORY_MAPPING:
        return CATEGORY_MAPPING[cleaned]
    # 2. Substring match (handles generated names like "Automotive Product 3")
    for key, master_cat in CATEGORY_MAPPING.items():
        if key in cleaned:
            return master_cat
    return category_name.strip().title()
