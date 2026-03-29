"""
Tests for SalesForecaster.
Run:  pytest tests/test_sales_forecaster.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
import numpy as np
import pandas as pd
from src.core.sales_forecaster import SalesForecaster


@pytest.fixture
def forecaster() -> SalesForecaster:
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=365, freq="D")
    trend = np.linspace(1000, 1500, 365)
    noise = np.random.normal(0, 80, 365)
    df    = pd.DataFrame({"date": dates, "sales": trend + noise})
    fc    = SalesForecaster(df, date_column="date")
    fc.prepare_features(target_col="sales", lags=[1, 7], moving_averages=[7])
    return fc


@pytest.fixture
def trained(forecaster) -> SalesForecaster:
    features = ["sales_lag1", "sales_lag7", "sales_ma7"]
    forecaster.train_model(features, "sales", model_type="random_forest")
    return forecaster


# ── prepare_features ─────────────────────────────────────────────────

class TestPrepareFeatures:
    def test_lag_columns_created(self, forecaster):
        assert "sales_lag1" in forecaster.data.columns
        assert "sales_lag7" in forecaster.data.columns

    def test_ma_columns_created(self, forecaster):
        assert "sales_ma7" in forecaster.data.columns

    def test_no_nan_after_prepare(self, forecaster):
        assert forecaster.data.isna().sum().sum() == 0

    def test_temporal_features_created(self, forecaster):
        assert "month"    in forecaster.data.columns
        assert "quarter"  in forecaster.data.columns


# ── train_model ──────────────────────────────────────────────────────

class TestTrainModel:
    def test_metrics_returned(self, trained):
        assert "random_forest" in trained.metrics

    def test_r2_between_0_and_1(self, trained):
        r2 = trained.metrics["random_forest"]["test_r2"]
        assert 0 <= r2 <= 1

    def test_rmse_positive(self, trained):
        assert trained.metrics["random_forest"]["test_rmse"] > 0

    def test_linear_regression_also_trains(self, forecaster):
        features = ["sales_lag1", "sales_lag7", "sales_ma7"]
        forecaster.train_model(features, "sales", model_type="linear_regression")
        assert "linear_regression" in forecaster.metrics


# ── forecast ─────────────────────────────────────────────────────────

class TestForecast:
    def test_returns_array(self, trained):
        feats   = ["sales_lag1", "sales_lag7", "sales_ma7"]
        last    = trained.data.iloc[-1][feats]
        future  = pd.DataFrame([last.values] * 10, columns=feats)
        result  = trained.forecast(future)
        assert result is not None
        assert len(result) == 10

    def test_untrained_model_returns_none(self, trained):
        assert trained.forecast(pd.DataFrame(), model_type="nonexistent") is None

    def test_forecast_values_positive(self, trained):
        feats   = ["sales_lag1", "sales_lag7", "sales_ma7"]
        last    = trained.data.iloc[-1][feats]
        future  = pd.DataFrame([last.values] * 5, columns=feats)
        preds   = trained.forecast(future)
        assert all(p > 0 for p in preds)


# ── get_feature_importance ────────────────────────────────────────────

class TestFeatureImportance:
    def test_returns_dataframe(self, trained):
        df = trained.get_feature_importance()
        assert isinstance(df, pd.DataFrame)

    def test_has_importance_column(self, trained):
        df = trained.get_feature_importance()
        assert "Importance" in df.columns

    def test_importances_sum_to_one(self, trained):
        df    = trained.get_feature_importance(top_n=100)
        total = df["Importance"].sum()
        assert abs(total - 1.0) < 0.01


# ── compare_models ────────────────────────────────────────────────────

class TestCompareModels:
    def test_compare_returns_dataframe(self, trained):
        assert isinstance(trained.compare_models(), pd.DataFrame)

    def test_compare_has_model_column(self, trained):
        assert "Model" in trained.compare_models().columns


# ── get_best_model ────────────────────────────────────────────────────

class TestGetBestModel:
    def test_returns_string(self, trained):
        assert isinstance(trained.get_best_model(), str)

    def test_returns_valid_model_name(self, trained):
        assert trained.get_best_model() in trained.models


# ── create_forecast_report ────────────────────────────────────────────

class TestForecastReport:
    def test_returns_dataframe(self, trained):
        feats   = ["sales_lag1", "sales_lag7", "sales_ma7"]
        last    = trained.data.iloc[-1][feats]
        future  = pd.DataFrame([last.values] * 30, columns=feats)
        preds   = trained.forecast(future)
        report  = trained.create_forecast_report(preds)
        assert isinstance(report, pd.DataFrame)

    def test_has_ci_columns(self, trained):
        feats   = ["sales_lag1", "sales_lag7", "sales_ma7"]
        last    = trained.data.iloc[-1][feats]
        future  = pd.DataFrame([last.values] * 30, columns=feats)
        preds   = trained.forecast(future)
        report  = trained.create_forecast_report(preds)
        assert "Lower_CI" in report.columns
        assert "Upper_CI" in report.columns

    def test_lower_less_than_upper(self, trained):
        feats   = ["sales_lag1", "sales_lag7", "sales_ma7"]
        last    = trained.data.iloc[-1][feats]
        future  = pd.DataFrame([last.values] * 30, columns=feats)
        preds   = trained.forecast(future)
        report  = trained.create_forecast_report(preds)
        assert (report["Lower_CI"] <= report["Upper_CI"]).all()
