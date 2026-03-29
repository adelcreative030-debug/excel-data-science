"""
Input validation helpers used across the toolkit.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def validate_dataframe(df, min_rows: int = 1) -> None:
    """Raise ValueError if *df* is not a usable DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}")
    if len(df) < min_rows:
        raise ValueError(f"DataFrame must have at least {min_rows} row(s); got {len(df)}")


def validate_column(df: pd.DataFrame, column: str) -> None:
    """Raise KeyError if *column* is absent from *df*."""
    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found. "
            f"Available columns: {list(df.columns)}"
        )


def validate_numeric_column(df: pd.DataFrame, column: str) -> None:
    """Raise TypeError if *column* is not numeric."""
    validate_column(df, column)
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise TypeError(
            f"Column '{column}' must be numeric; "
            f"found dtype '{df[column].dtype}'"
        )


def validate_file_path(path: str, must_exist: bool = True) -> Path:
    """Return a Path object; optionally check it exists."""
    p = Path(path)
    if must_exist and not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return p


def validate_confidence(confidence: float) -> None:
    """Raise ValueError if *confidence* is outside (0, 1)."""
    if not 0 < confidence < 1:
        raise ValueError(
            f"Confidence must be between 0 and 1 exclusive; got {confidence}"
        )


def validate_positive(value: float, name: str = "value") -> None:
    """Raise ValueError if *value* is not strictly positive."""
    if value <= 0:
        raise ValueError(f"'{name}' must be positive; got {value}")
