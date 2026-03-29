"""
Output formatting helpers: pretty-print dicts, tables, and metrics.
"""

import pandas as pd
from typing import Any, Dict


# ── Terminal width constant ───────────────────────────────────────────
_WIDTH = 60


def section(title: str, char: str = "─") -> str:
    """Return a section header string."""
    return f"\n{char * _WIDTH}\n  {title}\n{char * _WIDTH}"


def kv_table(data: Dict[str, Any], num_fmt: str = ".4f") -> str:
    """
    Format a dict as aligned key-value pairs.

    >>> print(kv_table({"mean": 2450.0, "p_value": 0.023}))
    mean ............................ 2450.0000
    p_value ........................    0.0230
    """
    lines = []
    for key, value in data.items():
        key_str = str(key)
        if isinstance(value, float):
            val_str = format(value, num_fmt)
        elif isinstance(value, bool):
            val_str = "✓ Yes" if value else "✗ No"
        else:
            val_str = str(value)
        dots = "." * max(2, _WIDTH - len(key_str) - len(val_str) - 2)
        lines.append(f"  {key_str} {dots} {val_str}")
    return "\n".join(lines)


def currency(value: float) -> str:
    """Format a number as USD currency string."""
    return f"${value:,.2f}"


def percentage(value: float, decimals: int = 2) -> str:
    """Format a 0-1 ratio as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def print_divider(char: str = "═", width: int = _WIDTH) -> None:
    print(char * width)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a simple Markdown table string."""
    header = "| " + " | ".join(df.columns) + " |"
    sep    = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows   = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, sep] + rows)
