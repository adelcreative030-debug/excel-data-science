"""
Excel Data Science Toolkit — Report Builder
Generates formatted multi-sheet Excel reports from analysis results.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

from src.utils.logger import get_logger

log = get_logger(__name__)

try:
    from openpyxl import Workbook
    from openpyxl.styles import (
        Font, PatternFill, Alignment, Border, Side, numbers
    )
    from openpyxl.utils import get_column_letter
    from openpyxl.chart import BarChart, LineChart, Reference
    _HAS_OPENPYXL = True
except ImportError:
    _HAS_OPENPYXL = False


# ── Colour palette (hex without #) ────────────────────────────────────
NAVY     = "1B3A6B"
BLUE     = "2563EB"
TEAL     = "0F766E"
GREEN    = "16A34A"
AMBER    = "D97706"
RED      = "DC2626"
LGRAY    = "E5E7EB"
DGRAY    = "4B5563"
WHITE    = "FFFFFF"
LT_BLUE  = "DBEAFE"
LT_GREEN = "DCFCE7"
LT_RED   = "FEE2E2"


def _cell_style(
    ws, row: int, col: int, *,
    value=None, bold=False, color=None, fill=None,
    align="left", num_fmt: Optional[str] = None,
    font_size: int = 11,
):
    """Write a value and apply basic formatting to one cell."""
    cell = ws.cell(row=row, column=col)
    if value is not None:
        cell.value = value
    if bold:
        cell.font = Font(bold=True, color=color or "000000", size=font_size)
    elif color:
        cell.font = Font(color=color, size=font_size)
    else:
        cell.font = Font(size=font_size)
    if fill:
        cell.fill = PatternFill(fill_type="solid", fgColor=fill)
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True)
    if num_fmt:
        cell.number_format = num_fmt
    return cell


def _header_row(ws, row: int, headers: list, fill=NAVY):
    """Write a styled header row."""
    for col, h in enumerate(headers, 1):
        _cell_style(ws, row, col, value=h, bold=True,
                    color=WHITE, fill=fill, align="center", font_size=11)


def _auto_width(ws, padding: int = 4):
    """Adjust column widths to fit content."""
    for col in ws.columns:
        max_len = max(
            (len(str(c.value)) if c.value else 0 for c in col), default=0
        )
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(
            max_len + padding, 50
        )


class ReportBuilder:
    """
    Generate a polished multi-sheet Excel report from analysis results.

    Example:
        >>> rb = ReportBuilder("Monthly_Sales_Report")
        >>> rb.add_cover(subtitle="Q4 2025 Analysis")
        >>> rb.add_dataframe(data,      sheet_name="Raw Data")
        >>> rb.add_statistics(stats_df, sheet_name="Summary Stats")
        >>> rb.add_ttest_result(result,  sheet_name="Regional Test")
        >>> rb.add_forecast(report_df,  sheet_name="30-Day Forecast")
        >>> rb.save("outputs/monthly_report.xlsx")
    """

    def __init__(self, title: str = "Data Analysis Report"):
        if not _HAS_OPENPYXL:
            raise ImportError("openpyxl is required: pip install openpyxl")
        self.title  = title
        self._wb    = Workbook()
        # Remove default sheet
        self._wb.remove(self._wb.active)
        log.info("ReportBuilder initialised — '%s'", title)

    # ── Cover sheet ───────────────────────────────────────────────────
    def add_cover(
        self,
        subtitle: str = "",
        author:   str = "Excel Data Science Toolkit",
    ) -> "ReportBuilder":
        """Add a styled cover / title sheet."""
        ws = self._wb.create_sheet("Cover")
        ws.sheet_view.showGridLines = False

        # Title
        ws.merge_cells("B2:H2")
        _cell_style(ws, 2, 2, value=self.title,
                    bold=True, color=NAVY, fill=LT_BLUE,
                    align="center", font_size=22)
        ws.row_dimensions[2].height = 48

        # Subtitle
        if subtitle:
            ws.merge_cells("B4:H4")
            _cell_style(ws, 4, 2, value=subtitle,
                        color=DGRAY, align="center", font_size=14)

        # Metadata
        for r, (label, val) in enumerate([
            ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Author",    author),
            ("Tool",      "Excel Data Science Toolkit v1.0"),
        ], start=6):
            _cell_style(ws, r, 2, value=label, bold=True, color=TEAL, font_size=11)
            _cell_style(ws, r, 3, value=val,   color=DGRAY, font_size=11)

        # Divider
        ws.merge_cells("B9:H9")
        cell = ws.cell(row=9, column=2)
        cell.fill = PatternFill(fill_type="solid", fgColor=NAVY)
        ws.row_dimensions[9].height = 4

        _auto_width(ws)
        return self

    # ── Raw DataFrame ─────────────────────────────────────────────────
    def add_dataframe(
        self,
        df:         pd.DataFrame,
        sheet_name: str = "Data",
        title:      str = "",
        freeze:     bool = True,
    ) -> "ReportBuilder":
        """Write a DataFrame as a formatted table."""
        ws = self._wb.create_sheet(sheet_name)

        start_row = 1
        if title:
            ws.merge_cells(start_row=1, start_column=1,
                           end_row=1, end_column=len(df.columns))
            _cell_style(ws, 1, 1, value=title, bold=True,
                        color=WHITE, fill=NAVY, align="center", font_size=13)
            ws.row_dimensions[1].height = 28
            start_row = 2

        # Header
        _header_row(ws, start_row, list(df.columns))
        ws.row_dimensions[start_row].height = 20

        # Data rows
        for r_idx, (_, row) in enumerate(df.iterrows(), start=start_row + 1):
            bg = LT_BLUE if r_idx % 2 == 0 else WHITE
            for c_idx, val in enumerate(row, 1):
                num_fmt = None
                if isinstance(val, float):
                    num_fmt = '#,##0.00'
                _cell_style(ws, r_idx, c_idx, value=val,
                             fill=bg, num_fmt=num_fmt)

        if freeze:
            ws.freeze_panes = ws.cell(row=start_row + 1, column=1)

        _auto_width(ws)
        log.info("Sheet '%s' added (%d rows)", sheet_name, len(df))
        return self

    # ── Descriptive Statistics ────────────────────────────────────────
    def add_statistics(
        self,
        stats_dict: Dict[str, Any],
        sheet_name: str = "Statistics",
        column_name: str = "",
    ) -> "ReportBuilder":
        """Write a descriptive-stats dict as a two-column table."""
        ws = self._wb.create_sheet(sheet_name)

        # Header
        title = f"Descriptive Statistics{' — ' + column_name if column_name else ''}"
        ws.merge_cells("A1:C1")
        _cell_style(ws, 1, 1, value=title, bold=True,
                    color=WHITE, fill=TEAL, align="center", font_size=13)
        ws.row_dimensions[1].height = 28

        _header_row(ws, 2, ["Statistic", "Value"], fill=DGRAY)

        LABELS = {
            "count":  "Count", "mean": "Mean", "median": "Median",
            "mode": "Mode", "std_dev": "Std Deviation", "variance": "Variance",
            "min": "Minimum", "q1": "Q1 (25th pct)", "q3": "Q3 (75th pct)",
            "max": "Maximum", "range": "Range", "iqr": "IQR",
            "skewness": "Skewness", "kurtosis": "Kurtosis",
            "coefficient_of_variation": "Coeff. of Variation (%)",
        }
        for r, (key, label) in enumerate(LABELS.items(), start=3):
            val = stats_dict.get(key)
            bg  = LT_BLUE if r % 2 == 0 else WHITE
            _cell_style(ws, r, 1, value=label, bold=True, fill=bg)
            _cell_style(ws, r, 2, value=val,
                         fill=bg,
                         num_fmt="#,##0.00" if isinstance(val, float) else None)

        _auto_width(ws)
        return self

    # ── T-Test result ─────────────────────────────────────────────────
    def add_ttest_result(
        self,
        result:     Dict[str, Any],
        group1_name: str = "Group A",
        group2_name: str = "Group B",
        sheet_name:  str = "T-Test",
    ) -> "ReportBuilder":
        """Write a t-test result dict as a formatted sheet."""
        ws = self._wb.create_sheet(sheet_name)

        ws.merge_cells("A1:C1")
        _cell_style(ws, 1, 1, value=f"T-Test: {group1_name} vs {group2_name}",
                    bold=True, color=WHITE, fill=NAVY, align="center", font_size=13)
        ws.row_dimensions[1].height = 28

        significant = result.get("significant_at_0.05", False)
        verdict_fill = LT_GREEN if significant else LT_RED

        rows = [
            (f"{group1_name} Mean",  result.get("group1_mean")),
            (f"{group2_name} Mean",  result.get("group2_mean")),
            ("Mean Difference",      result.get("mean_difference")),
            ("t-Statistic",          result.get("t_statistic")),
            ("p-Value",              result.get("p_value")),
            ("Significant @ 0.05?",  "✓ Yes" if significant else "✗ No"),
            ("Significant @ 0.01?",
             "✓ Yes" if result.get("significant_at_0.01") else "✗ No"),
            ("Interpretation",       result.get("interpretation")),
        ]
        _header_row(ws, 2, ["Metric", "Result"], fill=DGRAY)
        for r, (label, val) in enumerate(rows, start=3):
            bg = verdict_fill if "Significant" in label else (LT_BLUE if r % 2 == 0 else WHITE)
            _cell_style(ws, r, 1, value=label, bold=True, fill=bg)
            _cell_style(ws, r, 2, value=val,
                         fill=bg,
                         num_fmt="#,##0.0000" if isinstance(val, float) else None)

        _auto_width(ws)
        return self

    # ── ANOVA result ──────────────────────────────────────────────────
    def add_anova_result(
        self,
        result:     Dict[str, Any],
        sheet_name: str = "ANOVA",
    ) -> "ReportBuilder":
        """Write an ANOVA result dict."""
        ws = self._wb.create_sheet(sheet_name)

        ws.merge_cells("A1:C1")
        _cell_style(ws, 1, 1, value="One-Way ANOVA Results",
                    bold=True, color=WHITE, fill=TEAL, align="center", font_size=13)
        ws.row_dimensions[1].height = 28

        _header_row(ws, 2, ["Metric", "Value"], fill=DGRAY)
        significant = result.get("significant_at_0.05", False)
        summary_rows = [
            ("F-Statistic",    result.get("f_statistic")),
            ("p-Value",        result.get("p_value")),
            ("Groups",         result.get("num_groups")),
            ("Significant?",   "✓ Yes" if significant else "✗ No"),
            ("Interpretation", result.get("interpretation")),
        ]
        for r, (label, val) in enumerate(summary_rows, start=3):
            bg = LT_GREEN if (significant and "Significant" in label) else \
                 LT_RED if (not significant and "Significant" in label) else \
                 (LT_BLUE if r % 2 == 0 else WHITE)
            _cell_style(ws, r, 1, value=label, bold=True, fill=bg)
            _cell_style(ws, r, 2, value=val, fill=bg,
                         num_fmt="#,##0.0000" if isinstance(val, float) else None)

        # Group means sub-table
        means = result.get("group_means", {})
        if means:
            start = len(summary_rows) + 5
            ws.merge_cells(start_row=start - 1, start_column=1,
                           end_row=start - 1, end_column=2)
            _cell_style(ws, start - 1, 1, value="Group Means",
                        bold=True, color=WHITE, fill=DGRAY, align="center")
            _header_row(ws, start, ["Group", "Mean"], fill=DGRAY)
            for i, (grp, mean) in enumerate(
                sorted(means.items(), key=lambda x: -x[1]), start=start + 1
            ):
                bg = LT_BLUE if i % 2 == 0 else WHITE
                _cell_style(ws, i, 1, value=grp, fill=bg)
                _cell_style(ws, i, 2, value=mean, fill=bg, num_fmt="#,##0.00")

        _auto_width(ws)
        return self

    # ── Forecast table ────────────────────────────────────────────────
    def add_forecast(
        self,
        forecast_df: pd.DataFrame,
        sheet_name:  str = "Forecast",
        model_name:  str = "",
        test_r2:     Optional[float] = None,
    ) -> "ReportBuilder":
        """Write a forecast report DataFrame with colour-coded CI."""
        ws = self._wb.create_sheet(sheet_name)

        title = f"Sales Forecast{' — ' + model_name if model_name else ''}"
        ws.merge_cells(f"A1:{get_column_letter(len(forecast_df.columns))}1")
        _cell_style(ws, 1, 1, value=title, bold=True,
                    color=WHITE, fill=NAVY, align="center", font_size=13)
        ws.row_dimensions[1].height = 28

        if test_r2 is not None:
            ws.merge_cells(f"A2:{get_column_letter(len(forecast_df.columns))}2")
            _cell_style(ws, 2, 1, value=f"Model Test R² = {test_r2:.4f}",
                        color=TEAL, align="center", bold=True)

        start = 3 if test_r2 is not None else 2
        _header_row(ws, start, list(forecast_df.columns))

        for r_idx, (_, row) in enumerate(forecast_df.iterrows(), start=start + 1):
            bg = LT_BLUE if r_idx % 2 == 0 else WHITE
            for c_idx, (col, val) in enumerate(zip(forecast_df.columns, row), 1):
                nf = None
                if "CI" in col or col == "Forecast":
                    nf = '"$"#,##0.00'
                elif isinstance(val, float):
                    nf = "#,##0.00"
                _cell_style(ws, r_idx, c_idx, value=val, fill=bg, num_fmt=nf)

        ws.freeze_panes = ws.cell(row=start + 1, column=1)
        _auto_width(ws)
        return self

    # ── Correlation matrix ────────────────────────────────────────────
    def add_correlation(
        self,
        corr_df:    pd.DataFrame,
        sheet_name: str = "Correlation",
    ) -> "ReportBuilder":
        """Write a colour-coded correlation matrix."""
        ws = self._wb.create_sheet(sheet_name)

        ws.merge_cells(f"A1:{get_column_letter(len(corr_df.columns) + 1)}1")
        _cell_style(ws, 1, 1, value="Pearson Correlation Matrix",
                    bold=True, color=WHITE, fill=TEAL, align="center", font_size=13)
        ws.row_dimensions[1].height = 28

        # Column headers
        for c_idx, col in enumerate(corr_df.columns, 2):
            _cell_style(ws, 2, c_idx, value=col, bold=True,
                        color=WHITE, fill=DGRAY, align="center")
        # Row labels + values
        for r_idx, (row_label, row) in enumerate(corr_df.iterrows(), start=3):
            _cell_style(ws, r_idx, 1, value=row_label, bold=True,
                        color=WHITE, fill=DGRAY)
            for c_idx, val in enumerate(row, 2):
                if abs(val) >= 0.7:
                    bg = LT_GREEN if val > 0 else LT_RED
                elif abs(val) >= 0.4:
                    bg = "FEF3C7"  # light amber
                else:
                    bg = WHITE
                _cell_style(ws, r_idx, c_idx, value=round(val, 4),
                             fill=bg, align="center", num_fmt="0.0000")

        _auto_width(ws)
        return self

    # ── Save ──────────────────────────────────────────────────────────
    def save(self, output_path: str) -> str:
        """Save the workbook and return the path."""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._wb.save(p)
        log.info("Report saved → %s", p)
        print(f"✓ Report saved → {p}")
        return str(p)
