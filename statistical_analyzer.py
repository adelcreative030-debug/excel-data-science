"""
Excel Data Science - Statistical Analysis Script
Bonus Material #2: Python Integration Scripts Library

This script provides comprehensive statistical analysis tools for data analysis.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple, Any
import warnings

warnings.filterwarnings('ignore')


class StatisticalAnalyzer:
    """
    Comprehensive statistical analysis class for data analysis.
    
    Features:
    - Descriptive statistics
    - Hypothesis testing (t-test, chi-square)
    - Correlation and covariance analysis
    - Linear regression
    - Distribution analysis
    
    Example:
        >>> analyzer = StatisticalAnalyzer(data)
        >>> stats = analyzer.descriptive_stats('sales')
        >>> t_result = analyzer.t_test(group1, group2)
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the StatisticalAnalyzer.
        
        Args:
            data (pd.DataFrame): Input data for analysis
        """
        self.data = data
        self.results = {}
    
    def descriptive_stats(self, column: str) -> Dict[str, float]:
        """
        Calculate descriptive statistics for a column.
        
        Args:
            column (str): Column name
            
        Returns:
            dict: Descriptive statistics
            
        Example:
            >>> stats = analyzer.descriptive_stats('sales')
        """
        if column not in self.data.columns:
            print(f"✗ Column '{column}' not found")
            return {}
        
        col_data = self.data[column].dropna()
        
        stats_dict = {
            'count': len(col_data),
            'mean': col_data.mean(),
            'median': col_data.median(),
            'mode': col_data.mode()[0] if len(col_data.mode()) > 0 else None,
            'std_dev': col_data.std(),
            'variance': col_data.var(),
            'min': col_data.min(),
            'q1': col_data.quantile(0.25),
            'q3': col_data.quantile(0.75),
            'max': col_data.max(),
            'range': col_data.max() - col_data.min(),
            'iqr': col_data.quantile(0.75) - col_data.quantile(0.25),
            'skewness': col_data.skew(),
            'kurtosis': col_data.kurtosis(),
            'coefficient_of_variation': (col_data.std() / col_data.mean()) * 100
        }
        
        return stats_dict
    
    def t_test(self, group1: np.ndarray, group2: np.ndarray, 
               equal_var: bool = False) -> Dict[str, Any]:
        """
        Perform independent samples t-test.
        
        Args:
            group1 (np.ndarray): First group data
            group2 (np.ndarray): Second group data
            equal_var (bool): Assume equal variances
            
        Returns:
            dict: T-test results
            
        Example:
            >>> result = analyzer.t_test(north_sales, south_sales)
        """
        group1 = np.array(group1).flatten()
        group2 = np.array(group2).flatten()
        
        t_stat, p_value = stats.ttest_ind(group1, group2, equal_var=equal_var)
        
        result = {
            't_statistic': t_stat,
            'p_value': p_value,
            'significant_at_0.05': p_value < 0.05,
            'significant_at_0.01': p_value < 0.01,
            'group1_mean': group1.mean(),
            'group2_mean': group2.mean(),
            'mean_difference': group1.mean() - group2.mean(),
            'group1_std': group1.std(),
            'group2_std': group2.std(),
            'interpretation': self._interpret_ttest(p_value)
        }
        
        return result
    
    def _interpret_ttest(self, p_value: float) -> str:
        """Interpret t-test results."""
        if p_value < 0.01:
            return "Highly significant difference (p < 0.01)"
        elif p_value < 0.05:
            return "Significant difference (p < 0.05)"
        else:
            return "No significant difference (p >= 0.05)"
    
    def chi_square_test(self, contingency_table: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform chi-square test of independence.
        
        Args:
            contingency_table (pd.DataFrame): Contingency table
            
        Returns:
            dict: Chi-square test results
            
        Example:
            >>> contingency = pd.crosstab(data['region'], data['product'])
            >>> result = analyzer.chi_square_test(contingency)
        """
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
        
        result = {
            'chi_square_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'significant_at_0.05': p_value < 0.05,
            'expected_frequencies': expected,
            'interpretation': "Significant association" if p_value < 0.05 else "No significant association"
        }
        
        return result
    
    def correlation_matrix(self, columns: list = None) -> pd.DataFrame:
        """
        Calculate correlation matrix.
        
        Args:
            columns (list): Columns to include. If None, all numeric columns.
            
        Returns:
            pd.DataFrame: Correlation matrix
            
        Example:
            >>> corr = analyzer.correlation_matrix()
        """
        if columns is None:
            numeric_data = self.data.select_dtypes(include=[np.number])
        else:
            numeric_data = self.data[columns].select_dtypes(include=[np.number])
        
        return numeric_data.corr()
    
    def covariance_matrix(self, columns: list = None) -> pd.DataFrame:
        """
        Calculate covariance matrix.
        
        Args:
            columns (list): Columns to include. If None, all numeric columns.
            
        Returns:
            pd.DataFrame: Covariance matrix
        """
        if columns is None:
            numeric_data = self.data.select_dtypes(include=[np.number])
        else:
            numeric_data = self.data[columns].select_dtypes(include=[np.number])
        
        return numeric_data.cov()
    
    def linear_regression(self, x_col: str, y_col: str) -> Dict[str, Any]:
        """
        Perform linear regression analysis.
        
        Args:
            x_col (str): Independent variable column
            y_col (str): Dependent variable column
            
        Returns:
            dict: Regression results
            
        Example:
            >>> result = analyzer.linear_regression('marketing_spend', 'sales')
        """
        x = self.data[x_col].dropna()
        y = self.data[y_col].dropna()
        
        # Align data
        common_idx = x.index.intersection(y.index)
        x = x[common_idx]
        y = y[common_idx]
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        result = {
            'slope': slope,
            'intercept': intercept,
            'r_value': r_value,
            'r_squared': r_value**2,
            'adjusted_r_squared': 1 - (1 - r_value**2) * (len(x) - 1) / (len(x) - 2),
            'p_value': p_value,
            'standard_error': std_err,
            'significant': p_value < 0.05,
            'equation': f"y = {slope:.4f}x + {intercept:.4f}",
            'interpretation': f"For every unit increase in {x_col}, {y_col} increases by {slope:.4f}"
        }
        
        return result
    
    def confidence_interval(self, column: str, confidence: float = 0.95) -> Dict[str, float]:
        """
        Calculate confidence interval for a column.
        
        Args:
            column (str): Column name
            confidence (float): Confidence level (0-1)
            
        Returns:
            dict: Confidence interval results
            
        Example:
            >>> ci = analyzer.confidence_interval('sales', confidence=0.95)
        """
        col_data = self.data[column].dropna()
        n = len(col_data)
        mean = col_data.mean()
        std_err = col_data.std() / np.sqrt(n)
        
        # t-value for confidence interval
        t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
        margin_of_error = t_val * std_err
        
        result = {
            'mean': mean,
            'standard_error': std_err,
            'margin_of_error': margin_of_error,
            'lower_bound': mean - margin_of_error,
            'upper_bound': mean + margin_of_error,
            'confidence_level': confidence,
            'interpretation': f"We are {confidence*100:.0f}% confident that the true mean lies between {mean - margin_of_error:.2f} and {mean + margin_of_error:.2f}"
        }
        
        return result
    
    def anova(self, groups: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Perform one-way ANOVA test.
        
        Args:
            groups (dict): Dictionary of group names and data arrays
            
        Returns:
            dict: ANOVA results
            
        Example:
            >>> groups = {'North': north_data, 'South': south_data, 'East': east_data}
            >>> result = analyzer.anova(groups)
        """
        group_data = [np.array(data).flatten() for data in groups.values()]
        f_stat, p_value = stats.f_oneway(*group_data)
        
        result = {
            'f_statistic': f_stat,
            'p_value': p_value,
            'significant_at_0.05': p_value < 0.05,
            'num_groups': len(groups),
            'group_means': {name: np.array(data).mean() for name, data in groups.items()},
            'interpretation': "Significant difference between groups" if p_value < 0.05 else "No significant difference between groups"
        }
        
        return result
    
    def normality_test(self, column: str) -> Dict[str, Any]:
        """
        Perform Shapiro-Wilk normality test.
        
        Args:
            column (str): Column name
            
        Returns:
            dict: Normality test results
            
        Example:
            >>> result = analyzer.normality_test('sales')
        """
        col_data = self.data[column].dropna()
        
        if len(col_data) < 3:
            return {'error': 'Need at least 3 data points'}
        
        statistic, p_value = stats.shapiro(col_data)
        
        result = {
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > 0.05,
            'interpretation': "Data appears to be normally distributed" if p_value > 0.05 else "Data does not appear to be normally distributed"
        }
        
        return result
    
    def percentile(self, column: str, percentile: float) -> float:
        """
        Calculate percentile for a column.
        
        Args:
            column (str): Column name
            percentile (float): Percentile (0-100)
            
        Returns:
            float: Percentile value
            
        Example:
            >>> p90 = analyzer.percentile('sales', 90)
        """
        return np.percentile(self.data[column].dropna(), percentile)
    
    def create_summary_report(self, numeric_columns: list = None) -> pd.DataFrame:
        """
        Create a comprehensive summary report.
        
        Args:
            numeric_columns (list): Columns to include. If None, all numeric columns.
            
        Returns:
            pd.DataFrame: Summary report
        """
        if numeric_columns is None:
            numeric_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        report_data = []
        for col in numeric_columns:
            stats_dict = self.descriptive_stats(col)
            report_data.append({
                'Column': col,
                'Count': stats_dict.get('count'),
                'Mean': stats_dict.get('mean'),
                'Median': stats_dict.get('median'),
                'Std Dev': stats_dict.get('std_dev'),
                'Min': stats_dict.get('min'),
                'Max': stats_dict.get('max'),
                'Q1': stats_dict.get('q1'),
                'Q3': stats_dict.get('q3')
            })
        
        return pd.DataFrame(report_data)


# Example usage
if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'Region': np.repeat(['North', 'South', 'East', 'West'], 25),
        'Sales': np.concatenate([
            np.random.normal(2500, 500, 25),
            np.random.normal(1800, 400, 25),
            np.random.normal(2200, 450, 25),
            np.random.normal(2000, 480, 25)
        ]),
        'Marketing_Spend': np.random.normal(5000, 1000, 100),
        'Customer_Count': np.random.normal(500, 100, 100)
    })
    
    analyzer = StatisticalAnalyzer(sample_data)
    
    print("="*60)
    print("STATISTICAL ANALYSIS REPORT")
    print("="*60)
    
    # Descriptive statistics
    print("\n1. DESCRIPTIVE STATISTICS")
    print("-"*60)
    stats_result = analyzer.descriptive_stats('Sales')
    for key, value in stats_result.items():
        if isinstance(value, float):
            print(f"{key:.<30} {value:>15.2f}")
    
    # Correlation
    print("\n2. CORRELATION MATRIX")
    print("-"*60)
    corr = analyzer.correlation_matrix()
    print(corr)
    
    # Linear regression
    print("\n3. LINEAR REGRESSION (Marketing Spend vs Sales)")
    print("-"*60)
    reg_result = analyzer.linear_regression('Marketing_Spend', 'Sales')
    for key, value in reg_result.items():
        if isinstance(value, (int, float)):
            print(f"{key:.<30} {value:>15.4f}")
        else:
            print(f"{key:.<30} {value:>15}")
    
    # Confidence interval
    print("\n4. CONFIDENCE INTERVAL (95%)")
    print("-"*60)
    ci_result = analyzer.confidence_interval('Sales', confidence=0.95)
    for key, value in ci_result.items():
        if isinstance(value, float):
            print(f"{key:.<30} {value:>15.2f}")
    
    # Summary report
    print("\n5. SUMMARY REPORT")
    print("-"*60)
    report = analyzer.create_summary_report()
    print(report.to_string(index=False))
