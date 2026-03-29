"""
Excel Data Science - Sales Forecasting Script
Bonus Material #2: Python Integration Scripts Library

This script provides machine learning-based sales forecasting capabilities.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')


class SalesForecaster:
    """
    Machine learning-based sales forecasting class.
    
    Features:
    - Automatic feature engineering
    - Multiple forecasting models
    - Model evaluation and comparison
    - Future predictions
    
    Example:
        >>> forecaster = SalesForecaster(sales_data)
        >>> forecaster.prepare_features()
        >>> metrics = forecaster.train_model(['lag1', 'ma7'], 'sales')
        >>> forecast = forecaster.forecast(future_data)
    """
    
    def __init__(self, data: pd.DataFrame, date_column: str = None):
        """
        Initialize the SalesForecaster.
        
        Args:
            data (pd.DataFrame): Historical sales data
            date_column (str): Name of date column
        """
        self.data = data.copy()
        self.date_column = date_column
        self.models = {}
        self.metrics = {}
        self.feature_importance = {}
    
    def prepare_features(self, target_col: str = 'sales', lags: list = [1, 7, 30],
                        moving_averages: list = [7, 30]) -> pd.DataFrame:
        """
        Prepare features for forecasting.
        
        Args:
            target_col (str): Target column name
            lags (list): Lag periods to create
            moving_averages (list): Moving average periods
            
        Returns:
            pd.DataFrame: Data with engineered features
            
        Example:
            >>> forecaster.prepare_features(target_col='sales', lags=[1, 7, 30])
        """
        print("🔄 Preparing features...")
        
        # Create lag features
        for lag in lags:
            self.data[f'{target_col}_lag{lag}'] = self.data[target_col].shift(lag)
        
        # Create moving average features
        for ma in moving_averages:
            self.data[f'{target_col}_ma{ma}'] = self.data[target_col].rolling(ma).mean()
        
        # Create additional features
        self.data['day_of_week'] = pd.to_datetime(self.data[self.date_column]).dt.dayofweek if self.date_column else 0
        self.data['month'] = pd.to_datetime(self.data[self.date_column]).dt.month if self.date_column else 0
        self.data['quarter'] = pd.to_datetime(self.data[self.date_column]).dt.quarter if self.date_column else 0
        
        # Drop rows with NaN values
        self.data = self.data.dropna()
        
        print(f"✓ Features prepared. Shape: {self.data.shape}")
        return self.data
    
    def train_model(self, feature_cols: list, target_col: str = 'sales',
                   model_type: str = 'random_forest', test_size: float = 0.2) -> dict:
        """
        Train forecasting model.
        
        Args:
            feature_cols (list): Feature column names
            target_col (str): Target column name
            model_type (str): 'random_forest' or 'linear_regression'
            test_size (float): Test set proportion
            
        Returns:
            dict: Model metrics
            
        Example:
            >>> metrics = forecaster.train_model(['lag1', 'lag7', 'ma7'], 'sales')
        """
        print(f"\n🔄 Training {model_type} model...")
        
        X = self.data[feature_cols]
        y = self.data[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Train model
        if model_type == 'random_forest':
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            model = LinearRegression()
        
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        
        # Store model and metrics
        self.models[model_type] = model
        self.metrics[model_type] = {
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'feature_cols': feature_cols
        }
        
        # Feature importance for tree-based models
        if hasattr(model, 'feature_importances_'):
            self.feature_importance[model_type] = dict(
                zip(feature_cols, model.feature_importances_)
            )
        
        print(f"✓ Model trained successfully!")
        print(f"  Train R²: {train_r2:.4f}")
        print(f"  Test R²: {test_r2:.4f}")
        print(f"  Test RMSE: {test_rmse:.2f}")
        print(f"  Test MAE: {test_mae:.2f}")
        
        return self.metrics[model_type]
    
    def forecast(self, future_features: pd.DataFrame, model_type: str = 'random_forest') -> np.ndarray:
        """
        Make forecast for future periods.
        
        Args:
            future_features (pd.DataFrame): Features for future periods
            model_type (str): Model to use for forecasting
            
        Returns:
            np.ndarray: Forecast values
            
        Example:
            >>> forecast = forecaster.forecast(future_data)
        """
        if model_type not in self.models:
            print(f"✗ Model '{model_type}' not trained yet")
            return None
        
        model = self.models[model_type]
        predictions = model.predict(future_features)
        
        return predictions
    
    def get_feature_importance(self, model_type: str = 'random_forest', top_n: int = 10) -> pd.DataFrame:
        """
        Get feature importance from trained model.
        
        Args:
            model_type (str): Model type
            top_n (int): Number of top features to return
            
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        if model_type not in self.feature_importance:
            print(f"✗ No feature importance available for {model_type}")
            return None
        
        importance_dict = self.feature_importance[model_type]
        importance_df = pd.DataFrame(
            list(importance_dict.items()),
            columns=['Feature', 'Importance']
        ).sort_values('Importance', ascending=False).head(top_n)
        
        return importance_df
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare all trained models.
        
        Returns:
            pd.DataFrame: Model comparison
        """
        comparison_data = []
        
        for model_name, metrics in self.metrics.items():
            comparison_data.append({
                'Model': model_name,
                'Train R²': metrics['train_r2'],
                'Test R²': metrics['test_r2'],
                'Test RMSE': metrics['test_rmse'],
                'Test MAE': metrics['test_mae']
            })
        
        return pd.DataFrame(comparison_data)
    
    def get_best_model(self) -> str:
        """
        Get the best performing model based on test R².
        
        Returns:
            str: Best model name
        """
        best_model = max(self.metrics.items(), key=lambda x: x[1]['test_r2'])[0]
        return best_model
    
    def create_forecast_report(self, forecast_values: np.ndarray, 
                              future_dates: pd.DatetimeIndex = None) -> pd.DataFrame:
        """
        Create a forecast report.
        
        Args:
            forecast_values (np.ndarray): Forecast values
            future_dates (pd.DatetimeIndex): Future dates
            
        Returns:
            pd.DataFrame: Forecast report
        """
        report_data = {
            'Date': future_dates if future_dates is not None else range(len(forecast_values)),
            'Forecast': forecast_values
        }
        
        report_df = pd.DataFrame(report_data)
        
        # Add confidence intervals (simplified)
        std_error = np.std(forecast_values) * 0.1
        report_df['Lower_CI'] = report_df['Forecast'] - 1.96 * std_error
        report_df['Upper_CI'] = report_df['Forecast'] + 1.96 * std_error
        
        return report_df


# Example usage
if __name__ == "__main__":
    # Create sample sales data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    
    # Generate realistic sales data with trend and seasonality
    trend = np.linspace(1000, 1500, 365)
    seasonality = 200 * np.sin(np.arange(365) * 2 * np.pi / 365)
    noise = np.random.normal(0, 100, 365)
    sales = trend + seasonality + noise
    
    sample_data = pd.DataFrame({
        'Date': dates,
        'sales': sales
    })
    
    # Initialize forecaster
    forecaster = SalesForecaster(sample_data, date_column='Date')
    
    # Prepare features
    forecaster.prepare_features(target_col='sales', lags=[1, 7, 30], moving_averages=[7, 30])
    
    # Train models
    feature_cols = ['sales_lag1', 'sales_lag7', 'sales_lag30', 'sales_ma7', 'sales_ma30']
    
    print("\n" + "="*60)
    print("TRAINING RANDOM FOREST MODEL")
    print("="*60)
    rf_metrics = forecaster.train_model(feature_cols, 'sales', model_type='random_forest')
    
    print("\n" + "="*60)
    print("TRAINING LINEAR REGRESSION MODEL")
    print("="*60)
    lr_metrics = forecaster.train_model(feature_cols, 'sales', model_type='linear_regression')
    
    # Compare models
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    comparison = forecaster.compare_models()
    print(comparison.to_string(index=False))
    
    # Feature importance
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE (Top 5)")
    print("="*60)
    importance = forecaster.get_feature_importance(top_n=5)
    print(importance.to_string(index=False))
    
    # Make forecast
    print("\n" + "="*60)
    print("MAKING FORECAST")
    print("="*60)
    
    best_model = forecaster.get_best_model()
    print(f"Best model: {best_model}")
    
    # Create future features (simplified - using last known values)
    last_row = forecaster.data.iloc[-1]
    future_features = pd.DataFrame([last_row[feature_cols].values] * 30, columns=feature_cols)
    
    forecast = forecaster.forecast(future_features, model_type=best_model)
    
    # Create report
    future_dates = pd.date_range(sample_data['Date'].max() + pd.Timedelta(days=1), periods=30, freq='D')
    report = forecaster.create_forecast_report(forecast, future_dates)
    
    print("\nForecast Report (First 10 rows):")
    print(report.head(10).to_string(index=False))
