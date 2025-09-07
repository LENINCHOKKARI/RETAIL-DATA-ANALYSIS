"""
Automatic Dataset Downloader and Manager

This module provides a comprehensive system for downloading, caching, and managing
machine learning datasets from various sources.
"""

import os
import json
import hashlib
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import warnings

try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    from sklearn import datasets as sklearn_datasets
except ImportError:
    sklearn_datasets = None

try:
    import seaborn as sns
except ImportError:
    sns = None


class DatasetDownloader:
    """
    Comprehensive dataset downloader with caching, validation, and fallback support.
    """
    
    def __init__(self, cache_dir: str = "datasets/cache", registry_path: str = "datasets/dataset_registry.json"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = Path(registry_path)
        self.registry = self._load_registry()
        
    def _load_registry(self) -> Dict[str, Any]:
        """Load dataset registry from JSON file."""
        try:
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            warnings.warn(f"Registry file {self.registry_path} not found. Using empty registry.")
            return {}
    
    def _get_cache_path(self, dataset_name: str, category: str) -> Path:
        """Generate cache file path for dataset."""
        cache_filename = f"{category}_{dataset_name}.pkl"
        return self.cache_dir / cache_filename
    
    def _calculate_hash(self, data: Any) -> str:
        """Calculate hash for data integrity verification."""
        return hashlib.md5(str(data).encode()).hexdigest()[:8]
    
    def _download_from_url(self, url: str, **kwargs) -> pd.DataFrame:
        """Download dataset from URL."""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Determine file type and load accordingly
            if url.endswith('.csv'):
                return pd.read_csv(url, **kwargs)
            elif url.endswith('.json'):
                return pd.read_json(url, **kwargs)
            elif url.endswith(('.xlsx', '.xls')):
                return pd.read_excel(url, **kwargs)
            else:
                # Try CSV as default
                return pd.read_csv(url, **kwargs)
                
        except Exception as e:
            raise RuntimeError(f"Failed to download from {url}: {str(e)}")
    
    def _load_sklearn_dataset(self, dataset_info: Dict[str, Any]) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Load dataset from scikit-learn."""
        if sklearn_datasets is None:
            raise ImportError("scikit-learn not available")
        
        loader_name = dataset_info['loader'].split('.')[-1]
        
        if loader_name == 'load_iris':
            data = sklearn_datasets.load_iris()
        elif loader_name == 'load_boston':
            warnings.warn("Boston housing dataset is deprecated due to ethical concerns")
            data = sklearn_datasets.load_boston()
        elif loader_name == 'fetch_california_housing':
            data = sklearn_datasets.fetch_california_housing()
        else:
            raise ValueError(f"Unknown sklearn loader: {loader_name}")
        
        # Convert to DataFrame
        df = pd.DataFrame(data.data, columns=data.feature_names)
        target = pd.Series(data.target, name='target') if hasattr(data, 'target') else None
        
        return df, target
    
    def _load_seaborn_dataset(self, dataset_info: Dict[str, Any]) -> pd.DataFrame:
        """Load dataset from seaborn."""
        if sns is None:
            raise ImportError("seaborn not available")
        
        dataset_name = dataset_info.get('name', 'titanic')
        return sns.load_dataset(dataset_name)
    
    def _load_yahoo_finance_data(self, dataset_info: Dict[str, Any]) -> pd.DataFrame:
        """Load financial data from Yahoo Finance."""
        if yf is None:
            raise ImportError("yfinance not available")
        
        symbol = dataset_info.get('symbol', 'AAPL')
        period = dataset_info.get('period', '1y')
        
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        
        # Reset index to make Date a column
        data.reset_index(inplace=True)
        return data
    
    def download_dataset(self, dataset_name: str, category: str, force_download: bool = False) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Download and cache a dataset.
        
        Args:
            dataset_name: Name of the dataset
            category: Category (classification, regression, clustering, timeseries)
            force_download: Force re-download even if cached
            
        Returns:
            Tuple of (features_dataframe, target_series)
        """
        # Check cache first
        cache_path = self._get_cache_path(dataset_name, category)
        if cache_path.exists() and not force_download:
            try:
                cached_data = pd.read_pickle(cache_path)
                print(f"Loaded {dataset_name} from cache")
                return cached_data['features'], cached_data.get('target')
            except Exception as e:
                warnings.warn(f"Failed to load from cache: {e}")
        
        # Get dataset info from registry
        if category not in self.registry:
            raise ValueError(f"Category {category} not found in registry")
        
        if dataset_name not in self.registry[category]:
            raise ValueError(f"Dataset {dataset_name} not found in {category} category")
        
        dataset_info = self.registry[category][dataset_name]
        
        # Check if dataset is deprecated
        if dataset_info.get('deprecated', False):
            alternative = dataset_info.get('alternative')
            if alternative:
                warnings.warn(f"Dataset {dataset_name} is deprecated. Consider using {alternative}")
            else:
                warnings.warn(f"Dataset {dataset_name} is deprecated")
        
        # Download based on source
        source = dataset_info['source']
        features, target = None, None
        
        try:
            if source == 'sklearn':
                features, target = self._load_sklearn_dataset(dataset_info)
            elif source == 'seaborn':
                data = self._load_seaborn_dataset(dataset_info)
                # For seaborn datasets, we need to separate features and target
                if dataset_name == 'titanic':
                    target = data['survived'] if 'survived' in data.columns else None
                    features = data.drop(['survived'], axis=1, errors='ignore')
                else:
                    features = data
            elif source == 'yahoo_finance':
                features = self._load_yahoo_finance_data(dataset_info)
            elif source == 'uci' and 'url' in dataset_info:
                features = self._download_from_url(dataset_info['url'])
            else:
                raise ValueError(f"Unsupported source: {source}")
            
            # Cache the data
            cache_data = {'features': features, 'target': target}
            features.to_pickle(cache_path)
            
            print(f"Downloaded and cached {dataset_name}")
            return features, target
            
        except Exception as e:
            # Try to provide fallback data
            print(f"Failed to download {dataset_name}: {e}")
            return self._get_fallback_data(dataset_name, category)
    
    def _get_fallback_data(self, dataset_name: str, category: str) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Generate synthetic fallback data when download fails."""
        print(f"Generating synthetic fallback data for {dataset_name}")
        
        np.random.seed(42)  # For reproducibility
        
        if category == 'classification':
            if dataset_name == 'iris':
                # Generate iris-like data
                n_samples = 150
                features = np.random.randn(n_samples, 4)
                features[:, 0] += [5.0, 6.0, 7.0][np.repeat([0, 1, 2], 50)]  # Sepal length
                target = pd.Series(np.repeat([0, 1, 2], 50), name='species')
                df = pd.DataFrame(features, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
                return df, target
        
        elif category == 'regression':
            if dataset_name == 'california_housing':
                # Generate housing-like data
                n_samples = 1000
                features = np.random.randn(n_samples, 8)
                target = pd.Series(features.sum(axis=1) + np.random.randn(n_samples) * 0.1, name='price')
                df = pd.DataFrame(features, columns=[f'feature_{i}' for i in range(8)])
                return df, target
        
        # Default fallback
        n_samples, n_features = 100, 5
        features = pd.DataFrame(np.random.randn(n_samples, n_features), 
                              columns=[f'feature_{i}' for i in range(n_features)])
        target = pd.Series(np.random.randint(0, 2, n_samples), name='target')
        
        return features, target
    
    def list_available_datasets(self) -> Dict[str, list]:
        """List all available datasets by category."""
        return {category: list(datasets.keys()) for category, datasets in self.registry.items()}
    
    def get_dataset_info(self, dataset_name: str, category: str) -> Dict[str, Any]:
        """Get detailed information about a dataset."""
        if category not in self.registry or dataset_name not in self.registry[category]:
            raise ValueError(f"Dataset {dataset_name} not found in {category}")
        
        return self.registry[category][dataset_name]
    
    def clear_cache(self, dataset_name: Optional[str] = None, category: Optional[str] = None):
        """Clear cached datasets."""
        if dataset_name and category:
            cache_path = self._get_cache_path(dataset_name, category)
            if cache_path.exists():
                cache_path.unlink()
                print(f"Cleared cache for {dataset_name}")
        else:
            # Clear all cache
            for cache_file in self.cache_dir.glob("*.pkl"):
                cache_file.unlink()
            print("Cleared all cached datasets")


# Convenience functions
def load_dataset(dataset_name: str, category: str = 'classification', force_download: bool = False) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Convenience function to load a dataset.
    
    Args:
        dataset_name: Name of the dataset
        category: Category of the dataset
        force_download: Force re-download
        
    Returns:
        Tuple of (features, target)
    """
    downloader = DatasetDownloader()
    return downloader.download_dataset(dataset_name, category, force_download)


def list_datasets() -> Dict[str, list]:
    """List all available datasets."""
    downloader = DatasetDownloader()
    return downloader.list_available_datasets()


if __name__ == "__main__":
    # Demo usage
    downloader = DatasetDownloader()
    
    print("Available datasets:")
    for category, datasets in downloader.list_available_datasets().items():
        print(f"  {category}: {datasets}")
    
    # Load a sample dataset
    print("\nLoading iris dataset...")
    X, y = downloader.download_dataset('iris', 'classification')
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape if y is not None else 'None'}")
    print(f"First few rows:\n{X.head()}")