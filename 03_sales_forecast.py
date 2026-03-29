"""
Example 03 — End-to-End Sales Forecasting Pipeline
===================================================
Time-series data → Feature engineering → Train two models
→ Compare → 30-day forecast → Report

Run from the project root:
    python examples/03_sales_forecast.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from src.core.sales_forecaster import SalesForecaster
from src.utils.formatters      import section, currency

SAMPLE = "data/samples/timeseries_sales.csv"


def sparkline(vals, width: int = 36) -> str:
    chars  = " ▁▂▃▄▅▆▇█"
    lo, hi = min(vals), max(vals)
    span   = hi - lo or 1
    sub    = vals[::max(1, len(vals) // width)]
    return "".join(chars[int((v - lo) / span * 8)] for v in sub)


def main() -> None:

    # ── 1. Load data ──────────────────────────────────────────────────
    print(section("STEP 1 — Load Historical Sales Data"))
    data = pd.read_csv(SAMPLE, parse_dates=["date"])
    print(f"\n  Date range  : {data['date'].min().date()} → {data['date'].max().date()}")
    print(f"  Data points : {len(data):,}")
    print(f"  Min / Max   : {currency(data['sales'].min())} / {currency(data['sales'].max())}")
    print(f"  Mean        : {currency(data['sales'].mean())}")
    print(f"\n  Trend  {sparkline(data['sales'].tolist())}")

    # ── 2. Feature engineering ────────────────────────────────────────
    print(section("STEP 2 — Feature Engineering"))
    fc       = SalesForecaster(data, date_column="date")
    fc.prepare_features(
        target_col      = "sales",
        lags            = [1, 7, 14, 30],
        moving_averages = [7, 14, 30],
    )
    features = ["sales_lag1","sales_lag7","sales_lag14","sales_lag30",
                "sales_ma7","sales_ma14","sales_ma30"]
    print(f"\n  Features : {', '.join(features)}")
    print(f"  Training rows after NaN-drop : {len(fc.data):,}")

    # ── 3. Train models ───────────────────────────────────────────────
    print(section("STEP 3 — Train & Evaluate Models"))
    fc.train_model(features, "sales", model_type="random_forest")
    fc.train_model(features, "sales", model_type="linear_regression")

    comp = fc.compare_models()
    print(f"\n  {'Model':<24} {'Train R²':>9} {'Test R²':>9} {'RMSE':>14} {'MAE':>14}")
    print("  " + "─" * 74)
    for _, row in comp.iterrows():
        print(f"  {row['Model']:<24} {row['Train R²']:>9.4f} {row['Test R²']:>9.4f} "
              f"  {currency(row['Test RMSE']):>14} {currency(row['Test MAE']):>14}")

    best = fc.get_best_model()
    print(f"\n  → Best model : {best.replace('_',' ').upper()}  ✓")

    # ── 4. Feature importance ─────────────────────────────────────────
    print(section("STEP 4 — Feature Importance"))
    imp = fc.get_feature_importance("random_forest", top_n=7)
    print()
    for _, row in imp.iterrows():
        bar = "█" * int(row["Importance"] * 48)
        print(f"  {row['Feature']:<18} {bar:<50} {row['Importance']*100:5.1f}%")

    # ── 5. 30-Day forecast ────────────────────────────────────────────
    print(section("STEP 5 — 30-Day Forecast"))
    last_row    = fc.data.iloc[-1][features]
    future_inp  = pd.DataFrame([last_row.values] * 30, columns=features)
    predictions = fc.forecast(future_inp, model_type=best)
    future_dates = pd.date_range(
        data["date"].max() + pd.Timedelta(days=1), periods=30, freq="D"
    )
    report = fc.create_forecast_report(predictions, future_dates)

    print(f"\n  {'Date':<13} {'Forecast':>13}  {'Lower CI':>13}  {'Upper CI':>13}  Trend")
    print("  " + "─" * 65)
    for _, row in report.iterrows():
        bar = "▓" * int(row["Forecast"] / 6_500)
        print(f"  {str(row['Date'].date()):<13} "
              f"{currency(row['Forecast']):>13}  "
              f"{currency(row['Lower_CI']):>13}  "
              f"{currency(row['Upper_CI']):>13}  {bar}")

    # ── 6. Summary ────────────────────────────────────────────────────
    print(section("FORECAST SUMMARY"))
    metrics = fc.metrics[best]
    print(f"\n  Forecast window  : {future_dates[0].date()} → {future_dates[-1].date()}")
    print(f"  Model            : {best.replace('_',' ').title()}")
    print(f"  Test R²          : {metrics['test_r2']:.4f}")
    print(f"  Test RMSE        : {currency(metrics['test_rmse'])}")
    print(f"  Avg forecast     : {currency(report['Forecast'].mean())}")
    print(f"  Range            : {currency(report['Forecast'].min())} – "
          f"{currency(report['Forecast'].max())}")
    print(f"\n  Forecast trend   {sparkline(report['Forecast'].tolist())}")
    print("\n✓ Example 03 complete.\n")


if __name__ == "__main__":
    main()
