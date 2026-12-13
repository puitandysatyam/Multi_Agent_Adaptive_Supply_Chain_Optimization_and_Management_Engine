"""Generic adapter base: column mapping + validation for any tabular source."""

from typing import Dict, List

REQUIRED_CHECK = {}


def select_columns(df, mapping: Dict[str, str]):
    """Rename source columns to canonical names via mapping dict {canonical: source}."""
    out = df.copy()
    rename = {src: canon for canon, src in mapping.items()}
    out = out.rename(columns=rename)
    return out


def ensure_columns(df, required: List[str]):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def fill_defaults(df, defaults: Dict[str, object]):
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
    return df