<div align="center">

# 📊 Excel Data Science Toolkit

### *Master Modern Analytics in the Age of AI*

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)
[![Stars](https://img.shields.io/github/stars/yourusername/excel-data-science?style=for-the-badge&color=FFD700)](https://github.com/yourusername/excel-data-science/stargazers)

**A professional Python toolkit that extends Excel with statistical analysis, machine learning forecasting, and automated data cleaning — built for analysts who don't want to be engineers.**

[📖 Documentation](#documentation) · [🚀 Quick Start](#quick-start) · [💡 Examples](#examples) · [🤝 Contributing](#contributing)

---

</div>

## ✨ What This Toolkit Does

| Module | What It Solves |
|--------|----------------|
| `ExcelDataLoader` | Load, clean, and validate Excel files automatically |
| `StatisticalAnalyzer` | Run t-tests, ANOVA, regression, and confidence intervals |
| `SalesForecaster` | Train ML models and forecast future sales |
| `ChartGenerator` | Create publication-ready charts from data |
| `ReportBuilder` | Export formatted Excel reports with one line |

---

## 🗂️ Project Structure

```
excel-data-science/
│
├── 📁 src/
│   ├── 📁 core/                    # Core analysis modules
│   │   ├── data_loader.py          # Excel I/O and data cleaning
│   │   ├── statistical_analyzer.py # Statistical tests and analysis
│   │   └── sales_forecaster.py     # ML-based forecasting
│   │
│   ├── 📁 utils/                   # Helper utilities
│   │   ├── validators.py           # Data validation functions
│   │   ├── formatters.py           # Output formatting helpers
│   │   └── logger.py               # Logging configuration
│   │
│   └── 📁 visualization/           # Charting and dashboards
│       └── chart_generator.py      # Automated chart creation
│
├── 📁 notebooks/                   # Jupyter notebooks (tutorials)
│   ├── 01_data_cleaning.ipynb
│   ├── 02_statistical_analysis.ipynb
│   ├── 03_forecasting.ipynb
│   └── 04_end_to_end_project.ipynb
│
├── 📁 data/
│   └── samples/                    # Sample datasets for learning
│       ├── sales_data.csv
│       ├── regional_performance.csv
│       └── customer_churn.csv
│
├── 📁 examples/                    # Standalone example scripts
│   ├── 01_basic_analysis.py
│   ├── 02_regional_comparison.py
│   └── 03_sales_forecast.py
│
├── 📁 tests/                       # Unit tests
│   ├── test_data_loader.py
│   ├── test_statistical_analyzer.py
│   └── test_sales_forecaster.py
│
├── 📁 docs/                        # Extended documentation
│   ├── API_REFERENCE.md
│   ├── TUTORIALS.md
│   └── TROUBLESHOOTING.md
│
├── requirements.txt
├── requirements-dev.txt
├── setup.py
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
# Clone the repository
git clone https://github.com/yourusername/excel-data-science.git
cd excel-data-science

# Create virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Your First Analysis

```python
from src.core.data_loader import ExcelDataLoader
from src.core.statistical_analyzer import StatisticalAnalyzer
from src.core.sales_forecaster import SalesForecaster

# ── Step 1: Load & Clean Data ─────────────────────────────
loader = ExcelDataLoader("data/samples/sales_data.csv")
data   = loader.load_data()
clean  = loader.clean_data()

# ── Step 2: Analyze ───────────────────────────────────────
analyzer = StatisticalAnalyzer(clean)
stats    = analyzer.descriptive_stats("sales")
print(f"Mean Sales: ${stats['mean']:,.2f}")
print(f"Median Sales: ${stats['median']:,.2f}")

# ── Step 3: Compare Groups ────────────────────────────────
north = clean[clean["region"] == "North"]["sales"]
south = clean[clean["region"] == "South"]["sales"]
result = analyzer.t_test(north, south)
print(f"\nNorth vs South p-value: {result['p_value']:.4f}")
print(f"Significant? {result['significant_at_0.05']}")

# ── Step 4: Forecast ──────────────────────────────────────
forecaster = SalesForecaster(clean, date_column="date")
forecaster.prepare_features(target_col="sales")
forecaster.train_model(["sales_lag1", "sales_ma7"], "sales")
print("\nForecasting complete ✓")
```

### 3. Open the Notebooks

```bash
pip install jupyter
jupyter notebook notebooks/
```

Start with `01_data_cleaning.ipynb` — it walks through every concept step by step.

---

## 📚 Module Documentation

### `ExcelDataLoader`

```python
from src.core.data_loader import ExcelDataLoader

loader = ExcelDataLoader("sales_data.xlsx")

loader.load_data(sheet_name="Q4_Sales")   # Load specific sheet
loader.get_summary()                       # Data quality report
loader.handle_missing_values("median")    # Handle NaN values
loader.remove_duplicates()                # Drop duplicate rows
loader.detect_outliers(method="iqr")      # Find outliers
loader.standardize_text(["Region","Name"]) # Fix casing
loader.clean_data()                        # Run all steps at once
loader.export_to_excel("cleaned.xlsx")    # Save result
```

### `StatisticalAnalyzer`

```python
from src.core.statistical_analyzer import StatisticalAnalyzer

analyzer = StatisticalAnalyzer(data)

analyzer.descriptive_stats("sales")              # Mean, median, std, IQR...
analyzer.t_test(group_a, group_b)               # Two-sample t-test
analyzer.chi_square_test(contingency_table)     # Chi-square test
analyzer.correlation_matrix()                    # Pearson correlation
analyzer.linear_regression("spend", "revenue")  # Simple regression
analyzer.confidence_interval("sales", 0.95)     # 95% CI
analyzer.anova({"North": n, "South": s})        # One-way ANOVA
analyzer.normality_test("sales")                # Shapiro-Wilk test
analyzer.create_summary_report()                # Full report as DataFrame
```

### `SalesForecaster`

```python
from src.core.sales_forecaster import SalesForecaster

forecaster = SalesForecaster(data, date_column="date")

forecaster.prepare_features(lags=[1,7,30], moving_averages=[7,30])
forecaster.train_model(features, "sales", model_type="random_forest")
forecaster.train_model(features, "sales", model_type="linear_regression")
forecaster.compare_models()          # Side-by-side metrics table
forecaster.get_best_model()          # Auto-selects highest R²
forecaster.get_feature_importance()  # Which features matter most
forecaster.forecast(future_data)     # Make predictions
forecaster.create_forecast_report(predictions, future_dates)
```

---

## 💡 Examples

### Example 1 — Is Regional Performance Statistically Different?

```python
from src.core.data_loader import ExcelDataLoader
from src.core.statistical_analyzer import StatisticalAnalyzer

loader   = ExcelDataLoader("data/samples/regional_performance.csv")
data     = loader.load_data()
analyzer = StatisticalAnalyzer(data)

# Compare all four regions at once
groups = {
    region: data[data["region"] == region]["sales"].values
    for region in data["region"].unique()
}
result = analyzer.anova(groups)

print(f"F-statistic : {result['f_statistic']:.4f}")
print(f"p-value     : {result['p_value']:.4f}")
print(f"Conclusion  : {result['interpretation']}")
print("\nGroup means:")
for region, mean in result["group_means"].items():
    print(f"  {region:10s}: ${mean:,.2f}")
```

**Output:**
```
F-statistic : 18.4231
p-value     : 0.0000
Conclusion  : Significant difference between groups

Group means:
  North     : $2,450.00
  South     : $1,890.00
  East      : $2,200.00
  West      : $2,020.00
```

### Example 2 — 30-Day Sales Forecast

```python
from src.core.sales_forecaster import SalesForecaster
import pandas as pd

# Load historical data
data       = pd.read_csv("data/samples/sales_data.csv", parse_dates=["date"])
forecaster = SalesForecaster(data, date_column="date")

# Engineer features and train
forecaster.prepare_features(target_col="sales", lags=[1, 7, 30])
features = ["sales_lag1", "sales_lag7", "sales_lag30", "sales_ma7", "sales_ma30"]
forecaster.train_model(features, "sales", model_type="random_forest")

# Forecast next 30 days
last_known    = forecaster.data.iloc[-1][features]
future_input  = pd.DataFrame([last_known.values] * 30, columns=features)
predictions   = forecaster.forecast(future_input)

future_dates  = pd.date_range(data["date"].max() + pd.Timedelta(days=1), periods=30)
report        = forecaster.create_forecast_report(predictions, future_dates)
print(report.head(10).to_string(index=False))
```

---

## 🧪 Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_statistical_analyzer.py -v

# Run with coverage report
python -m pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html
```

---

## 📋 Requirements

```
Python >= 3.9
pandas >= 2.0
numpy >= 1.24
scipy >= 1.10
scikit-learn >= 1.3
openpyxl >= 3.1
matplotlib >= 3.7
seaborn >= 0.12
jupyter >= 1.0
```

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

```bash
# Fork the repo, then:
git clone https://github.com/YOUR_USERNAME/excel-data-science.git
git checkout -b feature/your-feature-name

# Make your changes, then:
git commit -m "feat: add amazing feature"
git push origin feature/your-feature-name
# Open a Pull Request on GitHub
```

Please read [CONTRIBUTING.md](docs/CONTRIBUTING.md) before submitting a PR.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with ❤️ for data analysts who want to level up**

⭐ Star this repo if it helped you!

</div>
