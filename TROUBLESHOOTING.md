# Troubleshooting Guide

---

## Installation Issues

### `pip install` fails with "externally managed environment"
Python 3.12+ on some Linux distros restricts system-wide installs.

```bash
# Solution: always use a virtual environment
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### `ModuleNotFoundError: No module named 'src'`
The project root must be on your Python path.

```bash
# Option 1: run scripts from the project root
cd excel-data-science
python examples/01_basic_analysis.py

# Option 2: install as editable package
pip install -e .
```

---

## Data Loading Issues

### `FileNotFoundError` when loading data
```python
# Wrong
loader = ExcelDataLoader("sales_data.xlsx")

# Right — use the path relative to where you run the script
loader = ExcelDataLoader("data/samples/sales_data.csv")
```

### `KeyError` — column not found
`standardize_text()` converts columns to Title Case. If you clean first and then reference columns, use Title Case names.

```python
# After clean_data(), "REGION" becomes "Region"
data[data["Region"] == "North"]   # ✓ correct
data[data["REGION"] == "North"]   # ✗ KeyError
```

---

## Statistical Issues

### T-test returns `p_value = NaN`
This happens when both groups are identical (zero variance). Check your data filters.

```python
# Debug
print(len(group1), group1.std())   # should be > 0
print(len(group2), group2.std())
```

### Normality test error: "Need at least 3 data points"
Shapiro-Wilk requires n ≥ 3. Filter your data before calling `normality_test()`.

---

## Forecasting Issues

### `KeyError` in `forecast()` — model not trained
Call `train_model()` before `forecast()`.

```python
forecaster.prepare_features(...)          # 1. engineer features
forecaster.train_model(features, "sales") # 2. train
forecaster.forecast(future_data)          # 3. predict
```

### All forecast values are identical
This happens when `future_features` contains the same row repeated.  
In production, update lag features row-by-row for an autoregressive forecast.

---

## Visualization Issues

### Charts not displaying (running in terminal)
`ChartGenerator` saves charts to disk — it does not display them.

```python
path = cg.bar_chart("region", "sales")
print(f"Chart saved to: {path}")
# Open the file with your OS image viewer
```

### Import error: `No module named 'seaborn'`
```bash
pip install seaborn matplotlib
```

---

## Still stuck?

Open a [GitHub Issue](https://github.com/yourusername/excel-data-science/issues) with a minimal reproducible example.
