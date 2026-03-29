"""
Example 01 — Basic Analysis Pipeline
=====================================
Load → Clean → Describe → Compare → Export

Run from the project root:
    python examples/01_basic_analysis.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from src.core.data_loader          import ExcelDataLoader
from src.core.statistical_analyzer import StatisticalAnalyzer
from src.utils.formatters          import section, kv_table, currency

SAMPLE = "data/samples/sales_data.csv"


def main() -> None:

    # ── 1. Load & Clean ───────────────────────────────────────────────
    print(section("STEP 1 — Load & Clean"))
    raw  = pd.read_csv(SAMPLE, parse_dates=["date"])
    xlsx = "/tmp/ex01_sales.xlsx"
    raw.to_excel(xlsx, index=False)

    loader = ExcelDataLoader(xlsx)
    loader.load_data()
    clean  = loader.clean_data(
        handle_missing=True, remove_dups=True,
        remove_outliers_flag=True, standardize=True,
    )
    s = loader.get_summary()
    print(f"\n  Rows loaded      : {len(raw)}")
    print(f"  Rows after clean : {len(clean)}")
    print(f"  Duplicates found : {s['duplicate_rows']}")
    print(f"  Missing values   : {sum(s['missing_values'].values())}")

    # ── 2. Descriptive statistics ─────────────────────────────────────
    print(section("STEP 2 — Descriptive Statistics"))
    analyzer = StatisticalAnalyzer(clean)
    stats    = analyzer.descriptive_stats("sales")
    print(kv_table({
        "Count"              : int(stats["count"]),
        "Mean"               : currency(stats["mean"]),
        "Median"             : currency(stats["median"]),
        "Std Dev"            : currency(stats["std_dev"]),
        "Min / Max"          : f"{currency(stats['min'])} / {currency(stats['max'])}",
        "IQR"                : currency(stats["iqr"]),
        "Skewness"           : round(stats["skewness"], 4),
        "Coeff of Variation" : f"{stats['coefficient_of_variation']:.1f}%",
    }))

    # ── 3. ANOVA ──────────────────────────────────────────────────────
    print(section("STEP 3 — Regional Comparison (ANOVA)"))
    groups = {r: clean[clean["region"] == r]["sales"].values
              for r in sorted(clean["region"].unique())}
    anova  = analyzer.anova(groups)
    print(f"\n  F-statistic : {anova['f_statistic']:.4f}")
    print(f"  p-value     : {anova['p_value']:.4f}")
    print(f"  Result      : {'✓ Significant' if anova['significant_at_0.05'] else '✗ Not significant'}")
    print("\n  Means by region:")
    for region, m in sorted(anova["group_means"].items(), key=lambda x: -x[1]):
        print(f"    {region:8s}  {'█' * int(m/200)}  {currency(m)}")

    # ── 4. Pairwise t-test: top two regions ──────────────────────────
    print(section("STEP 4 — Top 2 Regions T-Test"))
    top2   = sorted(anova["group_means"].items(), key=lambda x: -x[1])[:2]
    r1, r2 = top2[0][0], top2[1][0]
    g1     = clean[clean["region"] == r1]["sales"].values
    g2     = clean[clean["region"] == r2]["sales"].values
    tt     = analyzer.t_test(g1, g2)
    print(kv_table({
        f"{r1} mean"    : currency(tt["group1_mean"]),
        f"{r2} mean"    : currency(tt["group2_mean"]),
        "Difference"    : currency(tt["mean_difference"]),
        "t-statistic"   : round(tt["t_statistic"], 4),
        "p-value"       : round(tt["p_value"], 4),
        "Significant?"  : tt["significant_at_0.05"],
        "Conclusion"    : tt["interpretation"],
    }))

    # ── 5. Confidence interval ────────────────────────────────────────
    print(section("STEP 5 — 95% Confidence Interval"))
    ci = analyzer.confidence_interval("sales", confidence=0.95)
    print(f"\n  {ci['interpretation']}")
    print(f"\n  ├── Lower  {currency(ci['lower_bound'])}")
    print(f"  ├── Mean   {currency(ci['mean'])}")
    print(f"  └── Upper  {currency(ci['upper_bound'])}")

    # ── 6. Summary report ─────────────────────────────────────────────
    print(section("STEP 6 — Numeric Summary Report"))
    print(analyzer.create_summary_report().to_string(index=False))
    print("\n✓ Example 01 complete.\n")


if __name__ == "__main__":
    main()
