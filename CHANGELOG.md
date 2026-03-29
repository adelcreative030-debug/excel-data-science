# Changelog

All notable changes to this project will be documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] — 2026-03-28

### Added
- `ExcelDataLoader` — full Excel/CSV loading, cleaning, and export pipeline
- `StatisticalAnalyzer` — t-test, ANOVA, chi-square, regression, CI, normality test
- `SalesForecaster` — Random Forest and Linear Regression with lag/MA feature engineering
- `ChartGenerator` — bar, line, histogram, heatmap, box plot, forecast chart
- Utility modules: `logger`, `validators`, `formatters`
- 4 sample datasets (sales, timeseries, churn, messy)
- 3 complete runnable examples
- Full pytest test suite (3 test files, 55+ test cases)
- GitHub Actions CI (Python 3.9–3.12)
- MIT License

### Fixed
- Replaced deprecated `fillna(method='ffill')` with `.ffill()` (pandas 2.x compat)
- Corrected confidence interval calculation to use t-distribution residuals

### Notes
- Requires Python ≥ 3.9
- All examples are runnable with `python examples/NN_name.py` from the project root
