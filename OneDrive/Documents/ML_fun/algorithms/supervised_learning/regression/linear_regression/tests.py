"""
Comprehensive Test Suite for Linear Regression Implementations

Tests both from-scratch and professional implementations for correctness,
edge cases, and sklearn compatibility.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression, load_diabetes
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import warnings

# Import our implementations
from from_scratch import LinearRegressionFromScratch
from professional import LinearRegressionProfessional


class TestLinearRegressionFromScratch:
    """Test suite for from-scratch implementation."""
    
    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.X_simple = np.array([[1], [2], [3], [4], [5]], dtype=float)
        self.y_simple = np.array([2, 4, 6, 8, 10], dtype=float)  # Perfect linear relationship
        
        # Multi-feature dataset
        self.X_multi, self.y_multi = make_regression(
            n_samples=100, n_features=3, noise=0.1, random_state=42
        )
    
    def test_basic_functionality_normal_equation(self):
        """Test basic fit/predict functionality with normal equation."""
        model = LinearRegressionFromScratch(method='normal_equation')
        model.fit(self.X_simple, self.y_simple)
        
        # Check if model learned correct parameters
        assert model.coefficients_ is not None
        assert model.intercept_ is not None
        
        # For perfect linear data, should get near-perfect fit
        predictions = model.predict(self.X_simple)
        r2 = model.score(self.X_simple, self.y_simple)
        
        assert r2 > 0.99, f"R² should be > 0.99, got {r2}"
        np.testing.assert_allclose(predictions, self.y_simple, rtol=1e-10)
    
    def test_basic_functionality_gradient_descent(self):
        """Test basic fit/predict functionality with gradient descent."""
        model = LinearRegressionFromScratch(
            method='gradient_descent',
            learning_rate=0.01,
            max_iterations=1000
        )
        model.fit(self.X_simple, self.y_simple)
        
        # Check convergence
        assert len(model.cost_history_) > 0
        assert model.cost_history_[-1] < model.cost_history_[0]  # Cost should decrease
        
        # Check reasonable fit
        r2 = model.score(self.X_simple, self.y_simple)
        assert r2 > 0.95, f"R² should be > 0.95, got {r2}"
    
    def test_multifeature_dataset(self):
        """Test with multi-feature dataset."""
        for method in ['normal_equation', 'gradient_descent']:
            model = LinearRegressionFromScratch(method=method, max_iterations=2000)
            model.fit(self.X_multi, self.y_multi)
            
            assert len(model.coefficients_) == self.X_multi.shape[1]
            
            r2 = model.score(self.X_multi, self.y_multi)
            assert r2 > 0.8, f"R² should be > 0.8 for {method}, got {r2}"
    
    def test_edge_cases(self):
        """Test edge cases and error conditions."""
        model = LinearRegressionFromScratch()
        
        # Test prediction before fitting
        with pytest.raises(ValueError, match="Model must be fitted"):
            model.predict(self.X_simple)
        
        # Test mismatched dimensions
        with pytest.raises(ValueError, match="same number of samples"):
            model.fit(self.X_simple, self.y_simple[:-1])
        
        # Test single sample
        X_single = np.array([[1.0]])
        y_single = np.array([2.0])
        model.fit(X_single, y_single)
        pred = model.predict(X_single)
        assert len(pred) == 1
    
    def test_no_intercept(self):
        """Test fitting without intercept."""
        model = LinearRegressionFromScratch(fit_intercept=False)
        model.fit(self.X_simple, self.y_simple)
        
        assert model.intercept_ == 0
        assert model.coefficients_ is not None
    
    def test_mathematical_correctness(self):
        """Test against known analytical solution."""
        # Create data where we know the exact solution
        X = np.array([[1], [2], [3]], dtype=float)
        y = np.array([1, 3, 5], dtype=float)  # y = 2x - 1
        
        model = LinearRegressionFromScratch(method='normal_equation')
        model.fit(X, y)
        
        # Should learn coefficient ≈ 2 and intercept ≈ -1
        np.testing.assert_allclose(model.coefficients_[0], 2.0, rtol=1e-10)
        np.testing.assert_allclose(model.intercept_, -1.0, rtol=1e-10)
    
    def test_gradient_descent_convergence(self):
        """Test gradient descent convergence properties."""
        model = LinearRegressionFromScratch(
            method='gradient_descent',
            learning_rate=0.01,
            max_iterations=1000,
            tolerance=1e-8
        )
        model.fit(self.X_multi, self.y_multi)
        
        # Cost should be decreasing
        costs = model.cost_history_
        assert len(costs) > 1
        
        # Check that cost generally decreases (allowing for some noise)
        decreasing_trend = np.mean(np.diff(costs)) < 0
        assert decreasing_trend, "Cost should generally decrease during training"
    
    def test_learning_rate_sensitivity(self):
        """Test sensitivity to learning rate."""
        # Too high learning rate should cause divergence
        model_high_lr = LinearRegressionFromScratch(
            method='gradient_descent',
            learning_rate=10.0,  # Very high
            max_iterations=100
        )
        
        # Should either converge slowly or diverge
        try:
            model_high_lr.fit(self.X_simple, self.y_simple)
            # If it doesn't crash, cost should be reasonable
            final_cost = model_high_lr.cost_history_[-1]
            assert not np.isnan(final_cost), "Cost should not be NaN"
        except (ValueError, RuntimeWarning):
            # Expected for very high learning rates
            pass
    
    def test_reproducibility(self):
        """Test that results are reproducible."""
        model1 = LinearRegressionFromScratch(method='gradient_descent')
        model2 = LinearRegressionFromScratch(method='gradient_descent')
        
        # Set same random seed for both
        np.random.seed(42)
        model1.fit(self.X_multi, self.y_multi)
        
        np.random.seed(42)
        model2.fit(self.X_multi, self.y_multi)
        
        # Results should be identical
        np.testing.assert_allclose(model1.coefficients_, model2.coefficients_)
        np.testing.assert_allclose(model1.intercept_, model2.intercept_)


class TestLinearRegressionProfessional:
    """Test suite for professional implementation."""
    
    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.X_simple = np.array([[1], [2], [3], [4], [5]], dtype=float)
        self.y_simple = np.array([2, 4, 6, 8, 10], dtype=float)
        
        self.X_multi, self.y_multi = make_regression(
            n_samples=100, n_features=5, noise=0.1, random_state=42
        )
    
    def test_sklearn_compatibility(self):
        """Test compatibility with sklearn API."""
        model = LinearRegressionProfessional()
        
        # Test fit/predict interface
        model.fit(self.X_multi, self.y_multi)
        predictions = model.predict(self.X_multi)
        score = model.score(self.X_multi, self.y_multi)
        
        assert hasattr(model, 'coef_')
        assert hasattr(model, 'intercept_')
        assert len(predictions) == len(self.y_multi)
        assert 0 <= score <= 1
    
    def test_comparison_with_sklearn(self):
        """Compare results with sklearn LinearRegression."""
        # Our model
        our_model = LinearRegressionProfessional(normalize=False)
        our_model.fit(self.X_multi, self.y_multi)
        
        # Sklearn model
        sklearn_model = SklearnLinearRegression()
        sklearn_model.fit(self.X_multi, self.y_multi)
        
        # Results should be very close
        np.testing.assert_allclose(our_model.coef_, sklearn_model.coef_, rtol=1e-10)
        np.testing.assert_allclose(our_model.intercept_, sklearn_model.intercept_, rtol=1e-10)
        
        # Predictions should match
        our_pred = our_model.predict(self.X_multi)
        sklearn_pred = sklearn_model.predict(self.X_multi)
        np.testing.assert_allclose(our_pred, sklearn_pred, rtol=1e-10)
    
    def test_regularization(self):
        """Test L2 regularization (Ridge regression)."""
        # Create model with regularization
        model_reg = LinearRegressionProfessional(alpha=1.0)
        model_noreg = LinearRegressionProfessional(alpha=0.0)
        
        model_reg.fit(self.X_multi, self.y_multi)
        model_noreg.fit(self.X_multi, self.y_multi)
        
        # Regularized model should have smaller coefficient magnitudes
        reg_coef_norm = np.linalg.norm(model_reg.coef_)
        noreg_coef_norm = np.linalg.norm(model_noreg.coef_)
        
        assert reg_coef_norm <= noreg_coef_norm, "Regularization should reduce coefficient magnitudes"
    
    def test_normalization(self):
        """Test feature normalization."""
        # Create data with different scales
        X_scaled = self.X_multi.copy()
        X_scaled[:, 0] *= 1000  # Scale first feature
        
        model_norm = LinearRegressionProfessional(normalize=True)
        model_no_norm = LinearRegressionProfessional(normalize=False)
        
        model_norm.fit(X_scaled, self.y_multi)
        model_no_norm.fit(X_scaled, self.y_multi)
        
        # Both should give reasonable results, but normalized might be more stable
        score_norm = model_norm.score(X_scaled, self.y_multi)
        score_no_norm = model_no_norm.score(X_scaled, self.y_multi)
        
        assert score_norm > 0.5, "Normalized model should perform reasonably"
        assert score_no_norm > 0.5, "Non-normalized model should perform reasonably"
    
    def test_positive_constraint(self):
        """Test positive coefficient constraint."""
        model = LinearRegressionProfessional(positive=True)
        model.fit(self.X_multi, self.y_multi)
        
        # All coefficients should be non-negative
        assert np.all(model.coef_ >= 0), "All coefficients should be non-negative with positive=True"
    
    def test_different_solvers(self):
        """Test different solver methods."""
        solvers = ['svd', 'cholesky']
        results = {}
        
        for solver in solvers:
            model = LinearRegressionProfessional(solver=solver)
            model.fit(self.X_multi, self.y_multi)
            results[solver] = {
                'coef': model.coef_.copy(),
                'intercept': model.intercept_,
                'score': model.score(self.X_multi, self.y_multi)
            }
        
        # Results should be very similar across solvers
        for solver1 in solvers:
            for solver2 in solvers:
                if solver1 != solver2:
                    np.testing.assert_allclose(
                        results[solver1]['coef'], 
                        results[solver2]['coef'], 
                        rtol=1e-8,
                        err_msg=f"Coefficients should match between {solver1} and {solver2}"
                    )
    
    def test_feature_importance(self):
        """Test feature importance calculation."""
        model = LinearRegressionProfessional()
        model.fit(self.X_multi, self.y_multi)
        
        importance = model.get_feature_importance()
        
        assert len(importance) == self.X_multi.shape[1]
        assert np.all(importance >= 0), "Feature importance should be non-negative"
    
    def test_confidence_intervals(self):
        """Test confidence interval calculation."""
        model = LinearRegressionProfessional()
        model.fit(self.X_multi, self.y_multi)
        
        lower, upper = model.get_confidence_intervals(self.X_multi[:10])
        predictions = model.predict(self.X_multi[:10])
        
        assert len(lower) == 10
        assert len(upper) == 10
        assert np.all(lower <= predictions), "Lower bound should be <= prediction"
        assert np.all(predictions <= upper), "Prediction should be <= upper bound"
    
    def test_pandas_input(self):
        """Test with pandas DataFrame input."""
        df = pd.DataFrame(self.X_multi, columns=[f'feature_{i}' for i in range(self.X_multi.shape[1])])
        y_series = pd.Series(self.y_multi, name='target')
        
        model = LinearRegressionProfessional()
        model.fit(df, y_series)
        
        # Should store feature names
        assert hasattr(model, 'feature_names_in_')
        assert len(model.feature_names_in_) == df.shape[1]
        
        # Predictions should work with DataFrame
        predictions = model.predict(df)
        assert len(predictions) == len(y_series)
    
    def test_summary_statistics(self):
        """Test model summary functionality."""
        model = LinearRegressionProfessional()
        model.fit(self.X_multi, self.y_multi)
        
        summary = model.summary()
        
        required_keys = ['n_features', 'coefficients', 'intercept', 'rank']
        for key in required_keys:
            assert key in summary, f"Summary should contain {key}"
        
        assert summary['n_features'] == self.X_multi.shape[1]
        assert len(summary['coefficients']) == self.X_multi.shape[1]


class TestComparison:
    """Compare both implementations."""
    
    def setup_method(self):
        """Set up test data."""
        np.random.seed(42)
        self.X, self.y = make_regression(n_samples=50, n_features=2, noise=0.1, random_state=42)
    
    def test_implementations_agree(self):
        """Test that both implementations give similar results."""
        # From scratch (normal equation)
        model_scratch = LinearRegressionFromScratch(method='normal_equation')
        model_scratch.fit(self.X, self.y)
        
        # Professional
        model_prof = LinearRegressionProfessional()
        model_prof.fit(self.X, self.y)
        
        # Results should be very close
        np.testing.assert_allclose(
            model_scratch.coefficients_, 
            model_prof.coef_, 
            rtol=1e-10,
            err_msg="From-scratch and professional implementations should agree"
        )
        
        np.testing.assert_allclose(
            model_scratch.intercept_, 
            model_prof.intercept_, 
            rtol=1e-10,
            err_msg="Intercepts should match"
        )
    
    def test_performance_comparison(self):
        """Compare performance metrics."""
        models = {
            'scratch_normal': LinearRegressionFromScratch(method='normal_equation'),
            'scratch_gd': LinearRegressionFromScratch(method='gradient_descent', max_iterations=1000),
            'professional': LinearRegressionProfessional()
        }
        
        results = {}
        for name, model in models.items():
            model.fit(self.X, self.y)
            score = model.score(self.X, self.y)
            results[name] = score
        
        # All should achieve reasonable performance
        for name, score in results.items():
            assert score > 0.8, f"{name} should achieve R² > 0.8, got {score}"
        
        # Normal equation methods should be very close
        assert abs(results['scratch_normal'] - results['professional']) < 1e-10


def test_real_world_dataset():
    """Test on real-world dataset."""
    # Load diabetes dataset
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Test both implementations
    models = {
        'scratch': LinearRegressionFromScratch(method='normal_equation'),
        'professional': LinearRegressionProfessional(),
        'sklearn': SklearnLinearRegression()
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        
        results[name] = {'r2': r2, 'mse': mse}
    
    # All models should perform reasonably
    for name, metrics in results.items():
        assert metrics['r2'] > 0.3, f"{name} should achieve reasonable R² on diabetes dataset"
    
    # Our implementations should be close to sklearn
    assert abs(results['scratch']['r2'] - results['sklearn']['r2']) < 0.01
    assert abs(results['professional']['r2'] - results['sklearn']['r2']) < 0.01


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])