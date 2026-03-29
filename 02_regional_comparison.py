"""
Example 02 — Deep Regional Performance Comparison
==================================================
ANOVA → Pairwise T-Tests → Confidence Intervals
→ Normality → Regression

Run from the project root:
    python examples/02_regional_comparison.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from itertools import combinations
from src.core.statistical_analyzer import StatisticalAnalyzer
from src.utils.formatters          import section, currency

SAMPLE = "data/samples/sales_data.csv"

def main() -> None:
    data     = pd.read_csv(SAMPLE, parse_dates=["date"])
    analyzer = StatisticalAnalyzer(data)
    regions  = sorted(data["region"].unique())

    # ── 1. Descriptive stats per region ──────────────────────────────
    print(section("REGIONAL DESCRIPTIVE STATISTICS"))
    rows = []
    for r in regions:
        sub  = data[data["region"] == r]
        s    = StatisticalAnalyzer(sub).descriptive_stats("sales")
        rows.append({"Region": r, "N": int(s["count"]),
                     "Mean": currency(s["mean"]),
                     "Median": currency(s["median"]),
                     "Std Dev": currency(s["std_dev"]),
                     "Min": currency(s["min"]),
                     "Max": currency(s["max"])})
    print(pd.DataFrame(rows).to_string(index=False))

    # ── 2. ANOVA ──────────────────────────────────────────────────────
    print(section("ONE-WAY ANOVA"))
    groups = {r: data[data["region"] == r]["sales"].values for r in regions}
    anova  = analyzer.anova(groups)
    print(f"\n  H₀: All regional means are equal")
    print(f"  F-statistic : {anova['f_statistic']:.4f}")
    print(f"  p-value     : {anova['p_value']:.6f}")
    verdict = "✓ REJECT H₀ — at least one region differs (p < 0.05)" \
              if anova["significant_at_0.05"] \
              else "✗ FAIL TO REJECT H₀ — no significant difference"
    print(f"  {verdict}")

    # ── 3. Pairwise T-Tests ───────────────────────────────────────────
    print(section("PAIRWISE T-TESTS (Post-Hoc)"))
    print(f"\n  {'Comparison':<22} {'p-value':>9}  {'Sig?':>6}  Diff")
    print("  " + "─" * 55)
    for r1, r2 in combinations(regions, 2):
        g1  = data[data["region"] == r1]["sales"].values
        g2  = data[data["region"] == r2]["sales"].values
        res = analyzer.t_test(g1, g2)
        sig = "✓ Yes" if res["significant_at_0.05"] else "  No "
        direction = ">" if res["mean_difference"] > 0 else "<"
        print(f"  {r1} vs {r2:<12} {res['p_value']:>9.4f}  {sig}  "
              f"{currency(abs(res['mean_difference']))} ({r1} {direction} {r2})")

    # ── 4. Confidence intervals ───────────────────────────────────────
    print(section("95% CONFIDENCE INTERVALS BY REGION"))
    for r in regions:
        sub  = data[data["region"] == r]
        ci   = StatisticalAnalyzer(sub).confidence_interval("sales", 0.95)
        lo, hi, mn = currency(ci["lower_bound"]), currency(ci["upper_bound"]), currency(ci["mean"])
        me   = currency(ci["margin_of_error"])
        print(f"\n  {r:8s}  [{lo} ──── {mn} ──── {hi}]  ±{me}")

    # ── 5. Normality (Shapiro-Wilk) ───────────────────────────────────
    print(section("NORMALITY TEST — Shapiro-Wilk"))
    print(f"\n  {'Region':<10} {'W':>10}  {'p-value':>10}  {'Normal?':>9}")
    print("  " + "─" * 46)
    for r in regions:
        sub  = data[data["region"] == r]
        norm = StatisticalAnalyzer(sub).normality_test("sales")
        ok   = "✓ Yes" if norm["is_normal"] else "  No "
        print(f"  {r:<10} {norm['statistic']:>10.4f}  {norm['p_value']:>10.4f}  {ok:>9}")

    # ── 6. Regression: quantity → sales ──────────────────────────────
    print(section("LINEAR REGRESSION — Quantity → Sales"))
    reg = analyzer.linear_regression("quantity", "sales")
    print(f"\n  Equation  : {reg['equation']}")
    print(f"  R²        : {reg['r_squared']:.4f}")
    print(f"  p-value   : {reg['p_value']:.4f}")
    print(f"  {reg['interpretation']}")
    print("\n✓ Example 02 complete.\n")


if __name__ == "__main__":
    main()
