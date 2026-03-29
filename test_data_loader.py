"""
Tests for ExcelDataLoader.
Run:  pytest tests/test_data_loader.py -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import pandas as pd
import numpy as np
from src.core.data_loader import ExcelDataLoader


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 1],          # row 5 is a duplicate of row 0
        "name":        ["john smith", "JANE DOE", "bob johnson",
                        "alice williams", "charlie brown", "john smith"],
        "region":      ["NORTH", "south", "East", "WEST", "north", "NORTH"],
        "sales":       [1500.0, 2300.0, None, 3500.0, 2100.0, 1500.0],  # one NaN
    })


@pytest.fixture
def loader(sample_df, tmp_path) -> ExcelDataLoader:
    path = tmp_path / "test_data.xlsx"
    sample_df.to_excel(path, index=False)
    ldr = ExcelDataLoader(str(path))
    ldr.load_data()
    return ldr


# ── load_data ─────────────────────────────────────────────────────────

class TestLoadData:
    def test_loads_correct_shape(self, loader):
        assert loader.data.shape == (6, 4)

    def test_returns_dataframe(self, loader):
        assert isinstance(loader.data, pd.DataFrame)

    def test_missing_file_returns_none(self, tmp_path):
        ldr = ExcelDataLoader(str(tmp_path / "nonexistent.xlsx"))
        result = ldr.load_data()
        assert result is None


# ── get_summary ───────────────────────────────────────────────────────

class TestGetSummary:
    def test_returns_dict(self, loader):
        summary = loader.get_summary()
        assert isinstance(summary, dict)

    def test_reports_correct_row_count(self, loader):
        assert loader.get_summary()["rows"] == 6

    def test_reports_duplicate_count(self, loader):
        assert loader.get_summary()["duplicate_rows"] == 1

    def test_detects_missing_sales(self, loader):
        missing = loader.get_summary()["missing_values"]
        assert missing["sales"] == 1


# ── handle_missing_values ─────────────────────────────────────────────

class TestHandleMissingValues:
    def test_mean_fills_nan(self, loader):
        loader.handle_missing_values(method="mean")
        assert loader.data["sales"].isna().sum() == 0

    def test_median_fills_nan(self, loader):
        loader.handle_missing_values(method="median")
        assert loader.data["sales"].isna().sum() == 0

    def test_drop_reduces_rows(self, loader):
        before = len(loader.data)
        loader.handle_missing_values(method="drop")
        assert len(loader.data) < before


# ── remove_duplicates ─────────────────────────────────────────────────

class TestRemoveDuplicates:
    def test_removes_one_duplicate(self, loader):
        before = len(loader.data)
        loader.remove_duplicates()
        assert len(loader.data) == before - 1

    def test_cleaning_report_updated(self, loader):
        loader.remove_duplicates()
        assert loader.cleaning_report.get("duplicates_removed") == 1


# ── detect_outliers ───────────────────────────────────────────────────

class TestDetectOutliers:
    def test_returns_dict(self, loader):
        result = loader.detect_outliers(method="iqr")
        assert isinstance(result, dict)

    def test_zscore_method_works(self, loader):
        result = loader.detect_outliers(method="zscore", threshold=2)
        assert isinstance(result, dict)


# ── standardize_text ─────────────────────────────────────────────────

class TestStandardizeText:
    def test_proper_case_applied(self, loader):
        loader.standardize_text(columns=["region"])
        assert loader.data["region"].str.istitle().all()

    def test_all_text_cols_when_none_given(self, loader):
        loader.standardize_text()   # should not raise
        assert loader.data["name"].iloc[0] == "John Smith"


# ── clean_data ────────────────────────────────────────────────────────

class TestCleanData:
    def test_clean_data_runs_without_error(self, loader):
        result = loader.clean_data()
        assert result is not None

    def test_clean_data_reduces_rows(self, loader):
        original = len(loader.original_data)
        loader.clean_data()
        assert len(loader.data) <= original


# ── export_to_excel ───────────────────────────────────────────────────

class TestExportToExcel:
    def test_export_creates_file(self, loader, tmp_path):
        out = tmp_path / "output.xlsx"
        loader.clean_data()
        loader.export_to_excel(str(out))
        assert out.exists()

    def test_exported_file_has_data_sheet(self, loader, tmp_path):
        out = tmp_path / "output.xlsx"
        loader.clean_data()
        loader.export_to_excel(str(out))
        sheets = pd.ExcelFile(out).sheet_names
        assert "Data" in sheets
