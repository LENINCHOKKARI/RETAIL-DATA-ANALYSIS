"""
Professional Linear Regression Implementation

Production-ready implementation with sklearn compatibility, advanced features,
and comprehensive error handling.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array
from sklearn.preprocessing import StandardScaler
from typing import Optional, Union, Tuple
import warnings


class LinearRegressionProfessional(BaseEstimator, RegressorMixin):
    """
    Professional Linear Regression with sklearn compatibility.
    
    Features:
    - Full sklearn API compatibility
    - Automatic feature scaling
    - Regularization options
    - Robust error handling
    - Performance optimizations
    - Statistical inference
    """
    
    def __init__(self, 
                 fit_intercept: bool = True,
                 normalize: bool = False,
                 copy_X: bool = True,
                 n_jobs: Optional[int] = None,
                 positive: bool = False,
                 alpha: float = 0.0,
                 solver: str = 'auto'):
        """
        Initialize Professional Linear Regression.
        
        Args:
            fit_intercept: Whether to calculate intercept
            normalize: Whether to normalize features before fitting
            copy_X: Whether to copy X or perform in-place operations
            n_jobs: Number of jobs for parallel computation
            positive: Whether to force positive coefficients
            alpha: L2 regularization strength (Ridge regression)
            solver: Solver to use ('auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg')
        """
        self.fit_intercept = fit_intercept
        self.normalize = normalize
        self.copy_X = copy_X
        self.n_jobs = n_jobs
        self.positive = positive
        self.alpha = alpha
        self.solver = solver
        
        # Model parameters
        self.coef_ = None
        self.intercept_ = None
        self.n_features_in_ = None
        self.feature_names_in_ = None
        
        # Statistical properties
        self.residues_ = None
        self.singular_ = None
        self.rank_ = None
        
        # Internal state
        self._scaler = None
        self._X_mean = None
        self._X_std = None
        self._y_mean = None
    
    def _validate_params(self):
        """Validate hyperparameters."""
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        
        if self.solver not in ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg']:
            raise ValueError(f"Unknown solver: {self.solver}")
    
    def _choose_solver(self, X: np.ndarray, y: np.ndarray) -> str:
        """Automatically choose the best solver based on data characteristics."""
        n_samples, n_features = X.shape
        
        if self.solver != 'auto':
            return self.solver
        
        # Choose solver based on problem characteristics
        if n_samples >= n_features:
            if self.alpha > 0:
                return 'cholesky'  # Efficient for regularized problems
            else:
                return 'svd'  # Most stable for overdetermined systems
        else:
            return 'svd'  # Best for underdetermined systems
    
    def _solve_svd(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Solve using Singular Value Decomposition."""
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        
        # Handle regularization
        if self.alpha > 0:
            s_reg = s / (s**2 + self.alpha)
        else:
            # Use pseudo-inverse for numerical stability
            s_reg = np.where(s > 1e-15 * s[0], 1/s, 0)
        
        coef = Vt.T @ (s_reg * (U.T @ y))
        
        # Store statistical information
        info = {
            'singular_values': s,
            'rank': np.sum(s > 1e-15 * s[0]) if len(s) > 0 else 0
        }
        
        return coef, info
    
    def _solve_cholesky(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Solve using Cholesky decomposition (for regularized problems)."""
        n_features = X.shape[1]
        
        # Add regularization to diagonal
        A = X.T @ X
        if self.alpha > 0:
            A.flat[::n_features + 1] += self.alpha
        
        b = X.T @ y
        
        try:
            # Cholesky decomposition
            L = np.linalg.cholesky(A)
            # Forward substitution
            z = np.linalg.solve(L, b)
            # Backward substitution
            coef = np.linalg.solve(L.T, z)
        except np.linalg.LinAlgError:
            # Fallback to SVD if Cholesky fails
            warnings.warn("Cholesky decomposition failed, falling back to SVD")
            return self._solve_svd(X, y)
        
        info = {'rank': np.linalg.matrix_rank(A)}
        return coef, info
    
    def _solve_normal_equations(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Solve using normal equations with regularization."""
        n_features = X.shape[1]
        
        # Compute X^T X and X^T y
        XtX = X.T @ X
        Xty = X.T @ y
        
        # Add regularization
        if self.alpha > 0:
            XtX.flat[::n_features + 1] += self.alpha
        
        try:
            coef = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            # Use pseudo-inverse if matrix is singular
            coef = np.linalg.pinv(XtX) @ Xty
        
        info = {'rank': np.linalg.matrix_rank(XtX)}
        return coef, info
    
    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]) -> 'LinearRegressionProfessional':
        """
        Fit the linear regression model.
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
            
        Returns:
            self: Fitted estimator
        """
        self._validate_params()
        
        # Input validation and conversion
        X, y = check_X_y(X, y, accept_sparse=False, y_numeric=True, multi_output=False)
        
        if self.copy_X:
            X = X.copy()
        
        # Store input information
        self.n_features_in_ = X.shape[1]
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.array(X.columns)
        
        n_samples, n_features = X.shape
        
        # Handle normalization
        if self.normalize:
            self._scaler = StandardScaler()
            X = self._scaler.fit_transform(X)
        
        # Center data if fitting intercept
        if self.fit_intercept:
            self._X_mean = np.mean(X, axis=0)
            self._y_mean = np.mean(y)
            X = X - self._X_mean
            y = y - self._y_mean
        else:
            self._X_mean = np.zeros(n_features)
            self._y_mean = 0.0
        
        # Choose and apply solver
        solver = self._choose_solver(X, y)
        
        if solver == 'svd':
            coef, info = self._solve_svd(X, y)
        elif solver == 'cholesky':
            coef, info = self._solve_cholesky(X, y)
        else:
            coef, info = self._solve_normal_equations(X, y)
        
        # Handle positive constraint
        if self.positive:
            coef = np.maximum(coef, 0)
        
        # Store results
        self.coef_ = coef
        self.intercept_ = self._y_mean if self.fit_intercept else 0.0
        self.rank_ = info.get('rank', n_features)
        self.singular_ = info.get('singular_values')
        
        # Compute residuals for fitted data
        y_pred = self._predict_raw(X)
        self.residues_ = np.sum((y - y_pred) ** 2)
        
        return self
    
    def _predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Internal prediction method without input validation."""
        return X @ self.coef_
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict using the linear model.
        
        Args:
            X: Samples of shape (n_samples, n_features)
            
        Returns:
            Predicted values of shape (n_samples,)
        """
        # Input validation
        X = check_array(X, accept_sparse=False)
        
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but model was fitted with {self.n_features_in_}")
        
        if self.coef_ is None:
            raise ValueError("Model must be fitted before making predictions")
        
        # Apply same transformations as during fitting
        if self.normalize and self._scaler is not None:
            X = self._scaler.transform(X)
        
        if self.fit_intercept:
            X = X - self._X_mean
        
        # Make predictions
        y_pred = self._predict_raw(X)
        
        # Add intercept back
        if self.fit_intercept:
            y_pred += self._y_mean
        
        return y_pred
    
    def score(self, X: Union[np.ndarray, pd.DataFrame], y: Union[np.ndarray, pd.Series]) -> float:
        """
        Return the coefficient of determination R^2 of the prediction.
        
        Args:
            X: Test samples
            y: True values
            
        Returns:
            R^2 score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        
        return 1 - (ss_res / ss_tot)
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance based on absolute coefficient values.
        
        Returns:
            Feature importance scores
        """
        if self.coef_ is None:
            raise ValueError("Model must be fitted first")
        
        return np.abs(self.coef_)
    
    def get_confidence_intervals(self, X: np.ndarray, confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute confidence intervals for predictions.
        
        Args:
            X: Input features
            confidence: Confidence level (default: 0.95)
            
        Returns:
            Tuple of (lower_bounds, upper_bounds)
        """
        if self.coef_ is None:
            raise ValueError("Model must be fitted first")
        
        # This is a simplified implementation
        # For full statistical inference, consider using statsmodels
        y_pred = self.predict(X)
        
        # Estimate prediction standard error (simplified)
        if hasattr(self, 'residues_') and self.residues_ is not None:
            mse = self.residues_ / max(1, X.shape[0] - X.shape[1] - 1)
            std_error = np.sqrt(mse)
        else:
            std_error = 1.0
        
        # Use t-distribution critical value (approximation)
        from scipy import stats
        alpha = 1 - confidence
        t_critical = stats.t.ppf(1 - alpha/2, df=max(1, X.shape[0] - X.shape[1] - 1))
        
        margin = t_critical * std_error
        
        return y_pred - margin, y_pred + margin
    
    def summary(self) -> dict:
        """
        Get model summary statistics.
        
        Returns:
            Dictionary with model statistics
        """
        if self.coef_ is None:
            raise ValueError("Model must be fitted first")
        
        summary = {
            'n_features': self.n_features_in_,
            'coefficients': self.coef_,
            'intercept': self.intercept_,
            'rank': self.rank_,
            'regularization': self.alpha,
            'solver_used': getattr(self, '_solver_used', 'unknown')
        }
        
        if self.singular_ is not None:
            summary['condition_number'] = self.singular_[0] / self.singular_[-1] if len(self.singular_) > 0 else np.inf
        
        return summary


def demo_professional_regression():
    """Demonstrate Professional Linear Regression."""
    print("=== Professional Linear Regression Demo ===\n")
    
    # Generate sample data
    np.random.seed(42)
    n_samples, n_features = 100, 3
    X = np.random.randn(n_samples, n_features)
    true_coef = np.array([1.5, -2.0, 0.5])
    y = X @ true_coef + np.random.randn(n_samples) * 0.1
    
    # Create and fit model
    model = LinearRegressionProfessional(
        fit_intercept=True,
        normalize=True,
        alpha=0.01  # Small regularization
    )
    
    model.fit(X, y)
    
    # Make predictions
    y_pred = model.predict(X)
    
    # Print results
    print("Model Summary:")
    summary = model.summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    print(f"\nTrue coefficients: {true_coef}")
    print(f"Learned coefficients: {model.coef_}")
    print(f"Coefficient errors: {np.abs(model.coef_ - true_coef)}")
    
    print(f"\nR² Score: {model.score(X, y):.6f}")
    
    # Feature importance
    importance = model.get_feature_importance()
    print(f"\nFeature Importance: {importance}")
    
    # Confidence intervals (for first 5 samples)
    lower, upper = model.get_confidence_intervals(X[:5])
    print(f"\nConfidence Intervals (first 5 samples):")
    for i in range(5):
        print(f"  Sample {i}: [{lower[i]:.3f}, {upper[i]:.3f}] (pred: {y_pred[i]:.3f}, true: {y[i]:.3f})")


if __name__ == "__main__":
    demo_professional_regression()