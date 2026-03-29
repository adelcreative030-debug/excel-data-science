"""
Excel Data Science - Data Loader Script
Bonus Material #2: Python Integration Scripts Library

This script provides a comprehensive class for loading, exploring, and cleaning data from Excel files.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Any
import warnings

warnings.filterwarnings('ignore')


class ExcelDataLoader:
    """
    A comprehensive class for loading and processing data from Excel files.
    
    Features:
    - Load data from multiple sheets
    - Automatic data type detection
    - Missing value handling
    - Outlier detection and removal
    - Data quality reporting
    - Automatic export to Excel
    
    Example:
        >>> loader = ExcelDataLoader('sales_data.xlsx')
        >>> data = loader.load_data()
        >>> summary = loader.get_summary()
        >>> cleaned_data = loader.clean_data()
        >>> loader.export_to_excel('cleaned_data.xlsx')
    """
    
    def __init__(self, file_path: str):
        """
        Initialize the DataLoader with an Excel file path.
        
        Args:
            file_path (str): Path to the Excel file
        """
        self.file_path = file_path
        self.data = None
        self.original_data = None
        self.cleaning_report = {}
        
    def load_data(self, sheet_name: int = 0) -> pd.DataFrame:
        """
        Load data from an Excel file.
        
        Args:
            sheet_name (int or str): Sheet name or index to load. Default is 0 (first sheet)
            
        Returns:
            pd.DataFrame: Loaded data
            
        Example:
            >>> loader = ExcelDataLoader('data.xlsx')
            >>> data = loader.load_data(sheet_name='Sales')
        """
        try:
            self.data = pd.read_excel(self.file_path, sheet_name=sheet_name)
            self.original_data = self.data.copy()
            print(f"✓ Data loaded successfully: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
            return self.data
        except Exception as e:
            print(f"✗ Error loading data: {str(e)}")
            return None
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get a comprehensive summary of the loaded data.
        
        Returns:
            dict: Summary statistics including rows, columns, data types, missing values
            
        Example:
            >>> summary = loader.get_summary()
            >>> print(summary['missing_values'])
        """
        if self.data is None:
            print("✗ No data loaded. Please load data first.")
            return {}
        
        summary = {
            'rows': len(self.data),
            'columns': len(self.data.columns),
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024**2,
            'data_types': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict(),
            'missing_percentage': (self.data.isnull().sum() / len(self.data) * 100).to_dict(),
            'duplicate_rows': self.data.duplicated().sum(),
            'numeric_columns': self.data.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': self.data.select_dtypes(include=['object']).columns.tolist(),
            'datetime_columns': self.data.select_dtypes(include=['datetime64']).columns.tolist(),
        }
        
        return summary
    
    def get_statistics(self) -> pd.DataFrame:
        """
        Get descriptive statistics for numeric columns.
        
        Returns:
            pd.DataFrame: Descriptive statistics
            
        Example:
            >>> stats = loader.get_statistics()
            >>> print(stats)
        """
        if self.data is None:
            print("✗ No data loaded.")
            return None
        
        return self.data.describe()
    
    def handle_missing_values(self, method: str = 'mean', threshold: float = 0.5) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            method (str): 'mean', 'median', 'forward_fill', 'backward_fill', or 'drop'
            threshold (float): Drop columns with missing percentage > threshold (0-1)
            
        Returns:
            pd.DataFrame: Data with missing values handled
            
        Example:
            >>> cleaned = loader.handle_missing_values(method='mean', threshold=0.5)
        """
        if self.data is None:
            print("✗ No data loaded.")
            return None
        
        # Drop columns with too many missing values
        missing_pct = self.data.isnull().sum() / len(self.data)
        cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
        self.data = self.data.drop(columns=cols_to_drop)
        self.cleaning_report['dropped_columns'] = cols_to_drop
        
        # Handle remaining missing values
        if method == 'mean':
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            self.data[numeric_cols] = self.data[numeric_cols].fillna(self.data[numeric_cols].mean())
        elif method == 'median':
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            self.data[numeric_cols] = self.data[numeric_cols].fillna(self.data[numeric_cols].median())
        elif method == 'forward_fill':
            self.data = self.data.ffill()
        elif method == 'backward_fill':
            self.data = self.data.bfill()
        elif method == 'drop':
            self.data = self.data.dropna()
        
        print(f"✓ Missing values handled using '{method}' method")
        return self.data
    
    def remove_duplicates(self, subset: Optional[List[str]] = None, keep: str = 'first') -> pd.DataFrame:
        """
        Remove duplicate rows from the dataset.
        
        Args:
            subset (list): Column names to consider for duplicates. If None, all columns used.
            keep (str): 'first', 'last', or False (remove all duplicates)
            
        Returns:
            pd.DataFrame: Data without duplicates
            
        Example:
            >>> cleaned = loader.remove_duplicates()
        """
        if self.data is None:
            print("✗ No data loaded.")
            return None
        
        duplicates_before = self.data.duplicated(subset=subset).sum()
        self.data = self.data.drop_duplicates(subset=subset, keep=keep)
        duplicates_after = self.data.duplicated(subset=subset).sum()
        
        self.cleaning_report['duplicates_removed'] = duplicates_before - duplicates_after
        print(f"✓ Removed {duplicates_before - duplicates_after} duplicate rows")
        
        return self.data
    
    def detect_outliers(self, method: str = 'iqr', threshold: float = 1.5) -> Dict[str, List]:
        """
        Detect outliers in numeric columns.
        
        Args:
            method (str): 'iqr' (Interquartile Range) or 'zscore'
            threshold (float): IQR multiplier or z-score threshold
            
        Returns:
            dict: Outlier information by column
            
        Example:
            >>> outliers = loader.detect_outliers(method='iqr')
        """
        if self.data is None:
            print("✗ No data loaded.")
            return {}
        
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        outliers = {}
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outlier_mask = (self.data[col] < lower_bound) | (self.data[col] > upper_bound)
            elif method == 'zscore':
                z_scores = np.abs((self.data[col] - self.data[col].mean()) / self.data[col].std())
                outlier_mask = z_scores > threshold
            else:
                continue
            
            outlier_count = outlier_mask.sum()
            if outlier_count > 0:
                outliers[col] = {
                    'count': outlier_count,
                    'percentage': (outlier_count / len(self.data)) * 100,
                    'values': self.data[outlier_mask][col].tolist()[:5]  # First 5 outliers
                }
        
        print(f"✓ Detected outliers in {len(outliers)} columns")
        return outliers
    
    def remove_outliers(self, method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
        """
        Remove outliers from the dataset.
        
        Args:
            method (str): 'iqr' or 'zscore'
            threshold (float): IQR multiplier or z-score threshold
            
        Returns:
            pd.DataFrame: Data without outliers
            
        Example:
            >>> cleaned = loader.remove_outliers(method='iqr', threshold=1.5)
        """
        if self.data is None:
            print("✗ No data loaded.")
            return None
        
        rows_before = len(self.data)
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                self.data = self.data[(self.data[col] >= lower_bound) & (self.data[col] <= upper_bound)]
            elif method == 'zscore':
                z_scores = np.abs((self.data[col] - self.data[col].mean()) / self.data[col].std())
                self.data = self.data[z_scores <= threshold]
        
        rows_removed = rows_before - len(self.data)
        self.cleaning_report['outliers_removed'] = rows_removed
        print(f"✓ Removed {rows_removed} rows with outliers")
        
        return self.data
    
    def standardize_text(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Standardize text in specified columns (trim, proper case).
        
        Args:
            columns (list): Column names to standardize. If None, all text columns.
            
        Returns:
            pd.DataFrame: Data with standardized text
            
        Example:
            >>> cleaned = loader.standardize_text(columns=['Name', 'Region'])
        """
        if self.data is None:
            print("✗ No data loaded.")
            return None
        
        if columns is None:
            columns = self.data.select_dtypes(include=['object']).columns.tolist()
        
        for col in columns:
            if col in self.data.columns:
                self.data[col] = self.data[col].str.strip().str.title()
        
        print(f"✓ Standardized text in {len(columns)} columns")
        return self.data
    
    def clean_data(self, handle_missing: bool = True, remove_dups: bool = True, 
                   remove_outliers_flag: bool = True, standardize: bool = True) -> pd.DataFrame:
        """
        Perform comprehensive data cleaning.
        
        Args:
            handle_missing (bool): Handle missing values
            remove_dups (bool): Remove duplicates
            remove_outliers_flag (bool): Remove outliers
            standardize (bool): Standardize text
            
        Returns:
            pd.DataFrame: Cleaned data
            
        Example:
            >>> cleaned = loader.clean_data()
        """
        if self.data is None:
            print("✗ No data loaded.")
            return None
        
        print("\n🔄 Starting data cleaning process...")
        
        if remove_dups:
            self.remove_duplicates()
        
        if handle_missing:
            self.handle_missing_values(method='mean')
        
        if remove_outliers_flag:
            self.remove_outliers(method='iqr')
        
        if standardize:
            self.standardize_text()
        
        print("\n✓ Data cleaning completed!")
        print(f"  Original rows: {len(self.original_data)}")
        print(f"  Cleaned rows: {len(self.data)}")
        
        return self.data
    
    def export_to_excel(self, output_path: str, include_summary: bool = True) -> None:
        """
        Export cleaned data to Excel file.
        
        Args:
            output_path (str): Path for the output Excel file
            include_summary (bool): Include summary sheet
            
        Example:
            >>> loader.export_to_excel('cleaned_data.xlsx')
        """
        if self.data is None:
            print("✗ No data to export.")
            return
        
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                self.data.to_excel(writer, sheet_name='Data', index=False)
                
                if include_summary:
                    summary_df = pd.DataFrame({
                        'Metric': ['Total Rows', 'Total Columns', 'Duplicates Removed', 'Outliers Removed'],
                        'Value': [
                            len(self.data),
                            len(self.data.columns),
                            self.cleaning_report.get('duplicates_removed', 0),
                            self.cleaning_report.get('outliers_removed', 0)
                        ]
                    })
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
            
            print(f"✓ Data exported to {output_path}")
        except Exception as e:
            print(f"✗ Error exporting data: {str(e)}")


# Example usage
if __name__ == "__main__":
    # Create sample data
    sample_data = {
        'Customer_ID': [1, 2, 3, 4, 5, 1, 6, 7, 8, 9],
        'Name': ['john smith', 'JANE DOE', 'bob johnson', 'alice williams', 'charlie brown',
                 'john smith', 'diana prince', 'evan hunt', 'fiona green', 'george miller'],
        'Sales': [1500, 2300, 1200, 3500, 2100, 1500, 2800, 999999, 1800, 2200],
        'Region': ['North', 'SOUTH', 'east', 'WEST', 'north', 'North', 'South', 'East', 'West', 'North']
    }
    
    df = pd.DataFrame(sample_data)
    df.to_excel('/tmp/sample_data.xlsx', index=False)
    
    # Use the loader
    loader = ExcelDataLoader('/tmp/sample_data.xlsx')
    data = loader.load_data()
    print("\n" + "="*50)
    print("ORIGINAL DATA SUMMARY")
    print("="*50)
    summary = loader.get_summary()
    for key, value in summary.items():
        if key not in ['data_types', 'missing_values', 'missing_percentage']:
            print(f"{key}: {value}")
    
    print("\n" + "="*50)
    print("CLEANING DATA")
    print("="*50)
    cleaned = loader.clean_data()
    
    print("\n" + "="*50)
    print("CLEANED DATA SUMMARY")
    print("="*50)
    summary = loader.get_summary()
    for key, value in summary.items():
        if key not in ['data_types', 'missing_values', 'missing_percentage']:
            print(f"{key}: {value}")
    
    loader.export_to_excel('/tmp/cleaned_data.xlsx')
