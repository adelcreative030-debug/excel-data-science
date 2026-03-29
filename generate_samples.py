"""
Generate realistic sample datasets for learning and testing.
Run:  python data/samples/generate_samples.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
OUT = Path(__file__).parent


# ── 1. Regional Sales Data ────────────────────────────────────────────
def make_sales_data(n: int = 200) -> pd.DataFrame:
    regions = ["North", "South", "East", "West"]
    products = ["Laptop", "Mouse", "Keyboard", "Monitor", "Headset"]

    records = []
    for i in range(n):
        region  = np.random.choice(regions)
        product = np.random.choice(products)
        base    = {"North": 2450, "South": 1890, "East": 2200, "West": 2020}[region]
        sales   = max(200, np.random.normal(base, 520))
        records.append({
            "customer_id": f"C{i+1:04d}",
            "name":        np.random.choice(["Alice Johnson","Bob Smith","Carol White",
                                             "David Lee","Emma Davis","Frank Brown"]),
            "region":      region,
            "product":     product,
            "sales":       round(sales, 2),
            "quantity":    np.random.randint(1, 10),
            "date":        pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(np.random.uniform(0, 365))),
        })
    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    return df


# ── 2. Time-series sales (daily) for forecasting ─────────────────────
def make_timeseries_data(days: int = 730) -> pd.DataFrame:
    dates      = pd.date_range("2023-01-01", periods=days, freq="D")
    trend      = np.linspace(120_000, 200_000, days)
    seasonality = 25_000 * np.sin(np.arange(days) * 2 * np.pi / 365)
    weekly     = 8_000  * np.sin(np.arange(days) * 2 * np.pi / 7)
    noise      = np.random.normal(0, 5_000, days)
    sales      = np.maximum(0, trend + seasonality + weekly + noise)

    return pd.DataFrame({"date": dates, "sales": sales.round(2)})


# ── 3. Customer churn data ────────────────────────────────────────────
def make_churn_data(n: int = 500) -> pd.DataFrame:
    records = []
    for i in range(n):
        tenure   = np.random.randint(1, 60)
        charges  = round(np.random.uniform(20, 120), 2)
        tickets  = np.random.poisson(2)
        login    = np.random.randint(0, 90)
        # churn probability driven by features
        prob = 1 / (1 + np.exp(-(
            -2 + 0.04 * login - 0.02 * tenure + 0.01 * tickets
        )))
        churned = int(np.random.random() < prob)
        records.append({
            "customer_id":      f"U{i+1:05d}",
            "tenure_months":    tenure,
            "monthly_charges":  charges,
            "support_tickets":  tickets,
            "days_since_login": login,
            "contract":         np.random.choice(["Month-to-month","One year","Two year"]),
            "churned":          churned,
        })
    return pd.DataFrame(records)


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sales = make_sales_data()
    sales.to_csv(OUT / "sales_data.csv", index=False)
    print(f"✓ sales_data.csv          ({len(sales):,} rows)")

    ts = make_timeseries_data()
    ts.to_csv(OUT / "timeseries_sales.csv", index=False)
    print(f"✓ timeseries_sales.csv    ({len(ts):,} rows)")

    churn = make_churn_data()
    churn.to_csv(OUT / "customer_churn.csv", index=False)
    print(f"✓ customer_churn.csv      ({len(churn):,} rows)")

    # Introduce intentional quality issues for the cleaning tutorial
    messy = sales.copy()
    messy.loc[messy.sample(10).index, "sales"] = np.nan
    messy.loc[messy.sample(5).index, "region"] = messy.loc[messy.sample(5).index, "region"].str.upper()
    messy = pd.concat([messy, messy.sample(8)], ignore_index=True)
    messy.to_csv(OUT / "messy_sales_data.csv", index=False)
    print(f"✓ messy_sales_data.csv    ({len(messy):,} rows, intentionally dirty)")
