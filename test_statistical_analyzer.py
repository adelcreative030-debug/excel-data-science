"""
Tests for StatisticalAnalyzer.
Run:  pytest tests/test_statistical_analyzer.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import numpy as np
import pandas as pd
from src.core.statistical_analyzer import StatisticalAnalyzer


@pytest.fixture
def analyzer() -> StatisticalAnalyzer:
    np.random.seed(42)
    df = pd.DataFrame({
        "region":  np.repeat(["North", "South", "East", "West"], 25),
        "sales":   np.concatenate([
            np.random.normal(2500, 500, 25),
            np.random.normal(1800, 400, 25),
            np.random.normal(2200, 450, 25),
            np.random.normal(2000, 480, 25),
        ]),
        "spend":   np.random.normal(5000, 1000, 100),
    })
    return StatisticalAnalyzer(df)


# ── descriptive_stats ─────────────────────────────────────────────────

class TestDescriptiveStats:
    def test_returns_dict(self, analyzer):
        result = analyzer.descriptive_stats("sales")
        assert isinstance(result, dict)

    def test_expected_keys_present(self, analyzer):
        keys = analyzer.descriptive_stats("sales").keys()
        for k in ("mean", "median", "std_dev", "min", "max", "count", "skewness"):
            assert k in keys, f"Missing key: {k}"

    def test_count_correct(self, analyzer):
        assert analyzer.descriptive_stats("sales")["count"] == 100

    def test_missing_column_returns_empty(self, analyzer):
        assert analyzer.descriptive_stats("nonexistent") == {}

    def test_mean_roughly_correct(self, analyzer):
        north = analyzer.data[analyzer.data["region"] == "North"]["sales"]
        sa = StatisticalAnalyzer(pd.DataFrame({"sales": north}))
        assert abs(sa.descriptive_stats("sales")["mean"] - 2500) < 300


# ── t_test ────────────────────────────────────────────────────────────

class TestTTest:
    def test_returns_dict_with_p_value(self, analyzer):
        g1 = analyzer.data[analyzer.data["region"] == "North"]["sales"].values
        g2 = analyzer.data[analyzer.data["region"] == "South"]["sales"].values
        result = analyzer.t_test(g1, g2)
        assert "p_value" in result
        assert "t_statistic" in result

    def test_north_vs_south_significant(self, analyzer):
        g1 = analyzer.data[analyzer.data["region"] == "North"]["sales"].values
        g2 = analyzer.data[analyzer.data["region"] == "South"]["sales"].values
        result = analyzer.t_test(g1, g2)
        assert result["significant_at_0.05"] == True

    def test_identical_groups_not_significant(self, analyzer):
        g = analyzer.data["sales"].values[:25]
        result = analyzer.t_test(g, g)
        assert result["significant_at_0.05"] == False

    def test_mean_difference_sign(self, analyzer):
        g1 = np.array([10, 20, 30])
        g2 = np.array([1,  2,  3])
        result = analyzer.t_test(g1, g2)
        assert result["mean_difference"] > 0


# ── correlation_matrix ────────────────────────────────────────────────

class TestCorrelationMatrix:
    def test_returns_dataframe(self, analyzer):
        assert isinstance(analyzer.correlation_matrix(), pd.DataFrame)

    def test_diagonal_is_one(self, analyzer):
        corr = analyzer.correlation_matrix()
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)

    def test_symmetric(self, analyzer):
        corr = analyzer.correlation_matrix().values
        np.testing.assert_allclose(corr, corr.T, atol=1e-10)


# ── linear_regression ─────────────────────────────────────────────────

class TestLinearRegression:
    def test_returns_dict(self, analyzer):
        result = analyzer.linear_regression("spend", "sales")
        assert isinstance(result, dict)

    def test_r_squared_between_0_and_1(self, analyzer):
        r2 = analyzer.linear_regression("spend", "sales")["r_squared"]
        assert 0 <= r2 <= 1

    def test_equation_string_present(self, analyzer):
        assert "equation" in analyzer.linear_regression("spend", "sales")


# ── confidence_interval ───────────────────────────────────────────────

class TestConfidenceInterval:
    def test_lower_less_than_upper(self, analyzer):
        ci = analyzer.confidence_interval("sales")
        assert ci["lower_bound"] < ci["upper_bound"]

    def test_mean_inside_ci(self, analyzer):
        ci = analyzer.confidence_interval("sales")
        assert ci["lower_bound"] <= ci["mean"] <= ci["upper_bound"]

    def test_95_ci_wider_than_90(self, analyzer):
        ci95 = analyzer.confidence_interval("sales", 0.95)
        ci90 = analyzer.confidence_interval("sales", 0.90)
        width95 = ci95["upper_bound"] - ci95["lower_bound"]
        width90 = ci90["upper_bound"] - ci90["lower_bound"]
        assert width95 > width90


# ── anova ─────────────────────────────────────────────────────────────

class TestAnova:
    def test_returns_dict(self, analyzer):
        groups = {r: analyzer.data[analyzer.data["region"] == r]["sales"].values
                  for r in analyzer.data["region"].unique()}
        result = analyzer.anova(groups)
        assert isinstance(result, dict)

    def test_four_regions_significant(self, analyzer):
        groups = {r: analyzer.data[analyzer.data["region"] == r]["sales"].values
                  for r in analyzer.data["region"].unique()}
        result = analyzer.anova(groups)
        assert result["significant_at_0.05"] == True


# ── normality_test ────────────────────────────────────────────────────

class TestNormalityTest:
    def test_returns_dict(self, analyzer):
        result = analyzer.normality_test("sales")
        assert isinstance(result, dict)

    def test_normal_data_detected(self):
        np.random.seed(0)
        df = pd.DataFrame({"x": np.random.normal(0, 1, 100)})
        ana = StatisticalAnalyzer(df)
        assert ana.normality_test("x")["is_normal"] == True


# ── create_summary_report ─────────────────────────────────────────────

class TestSummaryReport:
    def test_returns_dataframe(self, analyzer):
        report = analyzer.create_summary_report()
        assert isinstance(report, pd.DataFrame)

    def test_has_numeric_columns_only(self, analyzer):
        report = analyzer.create_summary_report()
        assert "Column" in report.columns
        assert "Mean" in report.columns
