"""
Excel Data Science Toolkit — Chart Generator
Automated, publication-ready charts from DataFrames.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple

from src.utils.logger import get_logger

log = get_logger(__name__)

# ── Style defaults ────────────────────────────────────────────────────
PALETTE   = ["#2563EB", "#16A34A", "#D97706", "#DC2626", "#7C3AED", "#0F766E"]
BG_COLOR  = "#F9FAFB"
GRID_COLOR = "#E5E7EB"

plt.rcParams.update({
    "figure.facecolor":  BG_COLOR,
    "axes.facecolor":    BG_COLOR,
    "axes.edgecolor":    "#9CA3AF",
    "axes.grid":         True,
    "grid.color":        GRID_COLOR,
    "grid.linewidth":    0.8,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


class ChartGenerator:
    """
    Create publication-ready charts with a single method call.

    Example:
        >>> cg = ChartGenerator(data)
        >>> cg.bar_chart("region", "sales", title="Sales by Region")
        >>> cg.correlation_heatmap()
        >>> cg.forecast_chart(history, forecast, ci_lower, ci_upper)
    """

    def __init__(self, data: pd.DataFrame, output_dir: str = "outputs/charts"):
        self.data       = data
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Internal helper ───────────────────────────────────────────────
    def _save(self, fig: plt.Figure, filename: str) -> str:
        path = self.output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info("Chart saved → %s", path)
        return str(path)

    # ── Public methods ────────────────────────────────────────────────
    def bar_chart(
        self,
        category_col: str,
        value_col: str,
        title: str = "Bar Chart",
        agg: str = "sum",
        filename: str = "bar_chart.png",
    ) -> str:
        """Grouped bar chart with value labels on each bar."""
        grouped = self.data.groupby(category_col)[value_col].agg(agg).reset_index()
        grouped = grouped.sort_values(value_col, ascending=False)

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(grouped[category_col], grouped[value_col],
                      color=PALETTE[:len(grouped)], edgecolor="white", linewidth=0.6)

        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.01,
                    f"${h:,.0f}", ha="center", va="bottom", fontsize=9, color="#374151")

        ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1F2937")
        ax.set_xlabel(category_col.replace("_", " ").title(), fontsize=10, color="#4B5563")
        ax.set_ylabel(value_col.replace("_", " ").title(), fontsize=10, color="#4B5563")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        fig.tight_layout()
        return self._save(fig, filename)

    def line_chart(
        self,
        x_col: str,
        y_col: str,
        title: str = "Line Chart",
        filename: str = "line_chart.png",
    ) -> str:
        """Smooth line chart for time-series data."""
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(self.data[x_col], self.data[y_col],
                color=PALETTE[0], linewidth=2.2, zorder=3)
        ax.fill_between(self.data[x_col], self.data[y_col],
                        alpha=0.08, color=PALETTE[0])

        ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1F2937")
        ax.set_xlabel(x_col.replace("_", " ").title(), fontsize=10)
        ax.set_ylabel(y_col.replace("_", " ").title(), fontsize=10)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        return self._save(fig, filename)

    def correlation_heatmap(
        self,
        columns: Optional[List[str]] = None,
        title: str = "Correlation Matrix",
        filename: str = "correlation_heatmap.png",
    ) -> str:
        """Annotated correlation heatmap."""
        subset = self.data[columns] if columns else self.data.select_dtypes(include=np.number)
        corr   = subset.corr()

        fig, ax = plt.subplots(figsize=(max(6, len(corr)), max(5, len(corr) - 1)))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, center=0, linewidths=0.5,
            ax=ax, cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1F2937")
        fig.tight_layout()
        return self._save(fig, filename)

    def histogram(
        self,
        column: str,
        bins: int = 20,
        title: str = "Distribution",
        filename: str = "histogram.png",
    ) -> str:
        """Histogram with KDE overlay."""
        col_data = self.data[column].dropna()

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(col_data, bins=bins, color=PALETTE[0], edgecolor="white",
                alpha=0.75, density=True, zorder=2)

        from scipy.stats import gaussian_kde
        kde = gaussian_kde(col_data)
        x   = np.linspace(col_data.min(), col_data.max(), 300)
        ax.plot(x, kde(x), color=PALETTE[2], linewidth=2.2, label="KDE", zorder=3)

        ax.axvline(col_data.mean(),   color=PALETTE[3], linestyle="--", lw=1.6, label=f"Mean {col_data.mean():,.1f}")
        ax.axvline(col_data.median(), color=PALETTE[1], linestyle=":",  lw=1.6, label=f"Median {col_data.median():,.1f}")

        ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1F2937")
        ax.set_xlabel(column.replace("_", " ").title(), fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=9)
        fig.tight_layout()
        return self._save(fig, filename)

    def forecast_chart(
        self,
        history: pd.Series,
        forecast: pd.Series,
        ci_lower: pd.Series,
        ci_upper: pd.Series,
        title: str = "Sales Forecast",
        filename: str = "forecast.png",
    ) -> str:
        """Historical data + forecast + confidence interval ribbon."""
        fig, ax = plt.subplots(figsize=(13, 5))

        ax.plot(history.index, history.values,
                color=PALETTE[0], linewidth=2.2, label="Historical", zorder=3)
        ax.plot(forecast.index, forecast.values,
                color=PALETTE[2], linewidth=2.2, linestyle="--", label="Forecast", zorder=3)
        ax.fill_between(forecast.index, ci_lower.values, ci_upper.values,
                        color=PALETTE[2], alpha=0.15, label="95% Confidence Interval")

        # divider
        split = history.index[-1]
        ax.axvline(split, color="#9CA3AF", linestyle=":", linewidth=1.4)
        ax.text(split, ax.get_ylim()[1] * 0.97, "  Forecast →",
                fontsize=8, color="#6B7280", va="top")

        ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1F2937")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.legend(fontsize=9)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        return self._save(fig, filename)

    def box_plot(
        self,
        category_col: str,
        value_col: str,
        title: str = "Distribution by Group",
        filename: str = "boxplot.png",
    ) -> str:
        """Side-by-side box plots for group comparison."""
        fig, ax = plt.subplots(figsize=(10, 5))
        groups  = [g[value_col].dropna().values
                   for _, g in self.data.groupby(category_col)]
        labels  = list(self.data[category_col].unique())

        bp = ax.boxplot(groups, labels=labels, patch_artist=True,
                        medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.set_title(title, fontsize=14, fontweight="bold", pad=14, color="#1F2937")
        ax.set_xlabel(category_col.replace("_", " ").title(), fontsize=10)
        ax.set_ylabel(value_col.replace("_", " ").title(), fontsize=10)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        fig.tight_layout()
        return self._save(fig, filename)
