# API Reference

Complete reference for all public classes and methods.

---

## `ExcelDataLoader`

**Module:** `src.core.data_loader`

```python
from src.core.data_loader import ExcelDataLoader
loader = ExcelDataLoader(file_path)
```

### Constructor

| Parameter | Type | Description |
|-----------|------|-------------|
| `file_path` | `str` | Path to Excel or CSV file |

### Methods

#### `load_data(sheet_name=0)`
Load data from file. Returns `pd.DataFrame` or `None` on failure.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sheet_name` | `int \| str` | `0` | Sheet name or index |

#### `get_summary()`
Return a dict with rows, columns, dtypes, missing counts, and duplicates.

#### `handle_missing_values(method='mean', threshold=0.5)`
Fill or drop NaN values.

| `method` value | Behaviour |
|----------------|-----------|
| `'mean'` | Fill numeric NaN with column mean |
| `'median'` | Fill numeric NaN with column median |
| `'forward_fill'` | Propagate last valid observation forward |
| `'backward_fill'` | Propagate next valid observation backward |
| `'drop'` | Drop all rows with any NaN |

#### `remove_duplicates(subset=None, keep='first')`
Remove duplicate rows. `subset` limits comparison to listed columns.

#### `detect_outliers(method='iqr', threshold=1.5)`
Return a dict of columns → outlier info. Does **not** modify `self.data`.

#### `remove_outliers(method='iqr', threshold=1.5)`
Remove outlier rows from `self.data` in-place.

#### `standardize_text(columns=None)`
Apply `str.strip().str.title()` to text columns.

#### `clean_data(handle_missing, remove_dups, remove_outliers_flag, standardize)`
Run the full cleaning pipeline. All parameters are `bool`, default `True`.

#### `export_to_excel(output_path, include_summary=True)`
Write cleaned data to Excel. Adds a `Summary` sheet when `include_summary=True`.

---

## `StatisticalAnalyzer`

**Module:** `src.core.statistical_analyzer`

```python
from src.core.statistical_analyzer import StatisticalAnalyzer
analyzer = StatisticalAnalyzer(data)
```

### Constructor

| Parameter | Type | Description |
|-----------|------|-------------|
| `data` | `pd.DataFrame` | Dataset to analyze |

### Methods

#### `descriptive_stats(column) → dict`
Keys: `count`, `mean`, `median`, `mode`, `std_dev`, `variance`, `min`, `q1`, `q3`, `max`, `range`, `iqr`, `skewness`, `kurtosis`, `coefficient_of_variation`

#### `t_test(group1, group2, equal_var=False) → dict`
Independent samples t-test (Welch's by default).

Keys: `t_statistic`, `p_value`, `significant_at_0.05`, `significant_at_0.01`, `mean_difference`, `interpretation`

#### `chi_square_test(contingency_table) → dict`
Chi-square test of independence. Expects a `pd.DataFrame` contingency table.

#### `correlation_matrix(columns=None) → pd.DataFrame`
Pearson correlation. Pass `columns` to restrict to a subset.

#### `covariance_matrix(columns=None) → pd.DataFrame`

#### `linear_regression(x_col, y_col) → dict`
Keys: `slope`, `intercept`, `r_value`, `r_squared`, `adjusted_r_squared`, `p_value`, `standard_error`, `equation`, `interpretation`

#### `confidence_interval(column, confidence=0.95) → dict`
Keys: `mean`, `standard_error`, `margin_of_error`, `lower_bound`, `upper_bound`, `interpretation`

#### `anova(groups) → dict`
One-way ANOVA. `groups` is `{name: array, ...}`.

Keys: `f_statistic`, `p_value`, `significant_at_0.05`, `group_means`, `interpretation`

#### `normality_test(column) → dict`
Shapiro-Wilk test. Keys: `statistic`, `p_value`, `is_normal`, `interpretation`

#### `percentile(column, percentile) → float`

#### `create_summary_report(numeric_columns=None) → pd.DataFrame`
Full descriptive stats for all (or selected) numeric columns.

---

## `SalesForecaster`

**Module:** `src.core.sales_forecaster`

```python
from src.core.sales_forecaster import SalesForecaster
forecaster = SalesForecaster(data, date_column='date')
```

### Constructor

| Parameter | Type | Description |
|-----------|------|-------------|
| `data` | `pd.DataFrame` | Historical data |
| `date_column` | `str \| None` | Name of the date column |

### Methods

#### `prepare_features(target_col, lags, moving_averages) → pd.DataFrame`
Engineer lag and moving-average features. Drops NaN rows automatically.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `target_col` | `'sales'` | Column to predict |
| `lags` | `[1, 7, 30]` | List of lag periods (days) |
| `moving_averages` | `[7, 30]` | Rolling window sizes |

#### `train_model(feature_cols, target_col, model_type, test_size) → dict`
Train and evaluate a model. Returns metrics dict.

| `model_type` | Algorithm |
|-------------|-----------|
| `'random_forest'` | `RandomForestRegressor(n_estimators=100)` |
| `'linear_regression'` | `LinearRegression()` |

Metrics: `train_r2`, `test_r2`, `train_rmse`, `test_rmse`, `train_mae`, `test_mae`

#### `forecast(future_features, model_type) → np.ndarray`
Predict on new feature rows.

#### `get_feature_importance(model_type, top_n) → pd.DataFrame`
Available for tree-based models only.

#### `compare_models() → pd.DataFrame`
Side-by-side table of all trained models and their metrics.

#### `get_best_model() → str`
Returns the model name with highest `test_r2`.

#### `create_forecast_report(forecast_values, future_dates) → pd.DataFrame`
Columns: `Date`, `Forecast`, `Lower_CI`, `Upper_CI`

---

## `ChartGenerator`

**Module:** `src.visualization.chart_generator`

```python
from src.visualization.chart_generator import ChartGenerator
cg = ChartGenerator(data, output_dir='outputs/charts')
```

All chart methods save a PNG and return the file path as `str`.

| Method | Description |
|--------|-------------|
| `bar_chart(category_col, value_col, title, agg)` | Sorted bar chart with value labels |
| `line_chart(x_col, y_col, title)` | Line chart with fill |
| `correlation_heatmap(columns, title)` | Lower-triangle heatmap |
| `histogram(column, bins, title)` | Histogram + KDE + mean/median lines |
| `forecast_chart(history, forecast, ci_lower, ci_upper, title)` | History + dashed forecast + CI ribbon |
| `box_plot(category_col, value_col, title)` | Side-by-side box plots |
