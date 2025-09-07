"""
Linear Regression Implementation from Scratch

Educational implementation using only numpy for learning purposes.
Includes both Normal Equation and Gradient Descent methods with visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import warnings


class LinearRegressionFromScratch:
    """
    Linear Regression implemented from scratch for educational purposes.
    
    This implementation includes both analytical (Normal Equation) and 
    iterative (Gradient Descent) solutions with extensive comments and visualizations.
    """
    
    def __init__(self, method: str = 'normal_equation', learning_rate: float = 0.01, 
                 max_iterations: int = 1000, tolerance: float = 1e-6, fit_intercept: bool = True):
        """
        Initialize Linear Regression model.
        
        Args:
            method: 'normal_equation' or 'gradient_descent'
            learning_rate: Step size for gradient descent (ignored for normal equation)
            max_iterations: Maximum iterations for gradient descent
            tolerance: Convergence tolerance for gradient descent
            fit_intercept: Whether to fit intercept term
        """
        self.method = method
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.fit_intercept = fit_intercept
        
        # Model parameters (will be set during training)
        self.coefficients_ = None
        self.intercept_ = None
        
        # Training history (for gradient descent)
        self.cost_history_ = []
        self.coefficient_history_ = []
        
    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        """Add bias column to feature matrix."""
        return np.column_stack([np.ones(X.shape[0]), X])
    
    def _compute_cost(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        """
        Compute the cost function (Mean Squared Error).
        
        Cost = (1/2m) * Σ(h(x) - y)²
        """
        m = X.shape[0]
        predictions = X @ theta
        cost = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
        return cost
    
    def _normal_equation(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Solve using Normal Equation: θ = (X^T X)^(-1) X^T y
        
        This is the analytical solution that directly computes optimal parameters.
        """
        print("Using Normal Equation method...")
        
        # Check if X^T X is invertible
        XtX = X.T @ X
        
        # Check for multicollinearity
        if np.linalg.det(XtX) < 1e-10:
            warnings.warn("Matrix is close to singular. Consider using regularization.")
        
        try:
            # Compute (X^T X)^(-1) X^T y
            theta = np.linalg.inv(XtX) @ X.T @ y
            print(f"Normal equation solved successfully")
            return theta
        except np.linalg.LinAlgError:
            # Fallback to pseudo-inverse if matrix is singular
            warnings.warn("Using pseudo-inverse due to singular matrix")
            theta = np.linalg.pinv(X) @ y
            return theta
    
    def _gradient_descent(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Solve using Gradient Descent optimization.
        
        Iteratively updates parameters using the gradient of the cost function.
        """
        print("Using Gradient Descent method...")
        
        m, n = X.shape
        
        # Initialize parameters randomly
        theta = np.random.randn(n) * 0.01
        
        print(f"Initial cost: {self._compute_cost(X, y, theta):.6f}")
        
        for iteration in range(self.max_iterations):
            # Forward pass: compute predictions
            predictions = X @ theta
            
            # Compute cost
            cost = self._compute_cost(X, y, theta)
            self.cost_history_.append(cost)
            
            # Compute gradients
            # ∇J = (1/m) * X^T * (predictions - y)
            gradients = (1 / m) * X.T @ (predictions - y)
            
            # Update parameters
            # θ = θ - α * ∇J
            theta_new = theta - self.learning_rate * gradients
            
            # Store coefficient history for visualization
            self.coefficient_history_.append(theta.copy())
            
            # Check for convergence
            if iteration > 0:
                cost_change = abs(self.cost_history_[-2] - self.cost_history_[-1])
                if cost_change < self.tolerance:
                    print(f"Converged after {iteration + 1} iterations")
                    break
            
            theta = theta_new
            
            # Print progress every 100 iterations
            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}: Cost = {cost:.6f}")
        
        print(f"Final cost: {self.cost_history_[-1]:.6f}")
        return theta
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LinearRegressionFromScratch':
        """
        Train the linear regression model.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Target vector of shape (n_samples,)
        """
        # Input validation
        X = np.array(X)
        y = np.array(y)
        
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        
        print(f"Training Linear Regression on {X.shape[0]} samples with {X.shape[1]} features")
        
        # Add intercept term if requested
        if self.fit_intercept:
            X_with_intercept = self._add_intercept(X)
        else:
            X_with_intercept = X
        
        # Clear previous training history
        self.cost_history_ = []
        self.coefficient_history_ = []
        
        # Choose solution method
        if self.method == 'normal_equation':
            theta = self._normal_equation(X_with_intercept, y)
        elif self.method == 'gradient_descent':
            theta = self._gradient_descent(X_with_intercept, y)
        else:
            raise ValueError("Method must be 'normal_equation' or 'gradient_descent'")
        
        # Extract coefficients and intercept
        if self.fit_intercept:
            self.intercept_ = theta[0]
            self.coefficients_ = theta[1:]
        else:
            self.intercept_ = 0
            self.coefficients_ = theta
        
        print(f"Training completed!")
        print(f"Intercept: {self.intercept_:.6f}")
        print(f"Coefficients: {self.coefficients_}")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Predictions of shape (n_samples,)
        """
        if self.coefficients_ is None:
            raise ValueError("Model must be fitted before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Compute predictions: y = X * β + β₀
        predictions = X @ self.coefficients_ + self.intercept_
        return predictions
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate R² score (coefficient of determination).
        
        R² = 1 - (SS_res / SS_tot)
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)  # Residual sum of squares
        ss_tot = np.sum((y - np.mean(y)) ** 2)  # Total sum of squares
        
        r2_score = 1 - (ss_res / ss_tot)
        return r2_score
    
    def visualize_training(self, figsize: Tuple[int, int] = (15, 5)) -> None:
        """
        Visualize the training process (only for gradient descent).
        """
        if self.method != 'gradient_descent' or not self.cost_history_:
            print("Training visualization only available for gradient descent method")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Plot 1: Cost function over iterations
        axes[0].plot(self.cost_history_, 'b-', linewidth=2)
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Cost (MSE)')
        axes[0].set_title('Cost Function Convergence')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Parameter evolution (if we have coefficient history)
        if self.coefficient_history_:
            coeff_history = np.array(self.coefficient_history_)
            for i in range(min(3, coeff_history.shape[1])):  # Show max 3 coefficients
                axes[1].plot(coeff_history[:, i], label=f'θ_{i}', linewidth=2)
            axes[1].set_xlabel('Iteration')
            axes[1].set_ylabel('Parameter Value')
            axes[1].set_title('Parameter Evolution')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Learning rate analysis
        if len(self.cost_history_) > 10:
            # Show cost reduction rate
            cost_diff = np.diff(self.cost_history_)
            axes[2].plot(cost_diff, 'r-', linewidth=2)
            axes[2].set_xlabel('Iteration')
            axes[2].set_ylabel('Cost Change')
            axes[2].set_title('Cost Reduction Rate')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_predictions(self, X: np.ndarray, y: np.ndarray, 
                            feature_idx: int = 0, figsize: Tuple[int, int] = (10, 6)) -> None:
        """
        Visualize predictions vs actual values for a single feature.
        
        Args:
            X: Feature matrix
            y: True target values
            feature_idx: Index of feature to plot (for multi-dimensional data)
        """
        if X.shape[1] == 1:
            x_plot = X.flatten()
        else:
            x_plot = X[:, feature_idx]
        
        y_pred = self.predict(X)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Regression line
        sorted_idx = np.argsort(x_plot)
        ax1.scatter(x_plot, y, alpha=0.6, color='blue', label='Actual')
        ax1.plot(x_plot[sorted_idx], y_pred[sorted_idx], 'r-', linewidth=2, label='Predicted')
        ax1.set_xlabel(f'Feature {feature_idx}')
        ax1.set_ylabel('Target')
        ax1.set_title('Linear Regression Fit')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Residuals
        residuals = y - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.6, color='green')
        ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print model statistics
        r2 = self.score(X, y)
        mse = np.mean((y - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y - y_pred))
        
        print(f"\nModel Performance:")
        print(f"R² Score: {r2:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")


def demo_linear_regression():
    """Demonstrate Linear Regression with synthetic data."""
    print("=== Linear Regression From Scratch Demo ===\n")
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 100
    X = np.random.randn(n_samples, 1) * 2
    true_coeff = 3.5
    true_intercept = 1.2
    noise = np.random.randn(n_samples) * 0.5
    y = true_coeff * X.flatten() + true_intercept + noise
    
    print(f"Generated synthetic data:")
    print(f"True coefficient: {true_coeff}")
    print(f"True intercept: {true_intercept}")
    print(f"Samples: {n_samples}")
    print()
    
    # Compare both methods
    methods = ['normal_equation', 'gradient_descent']
    
    for method in methods:
        print(f"\n--- Testing {method.replace('_', ' ').title()} ---")
        
        # Create and train model
        model = LinearRegressionFromScratch(
            method=method,
            learning_rate=0.01,
            max_iterations=1000
        )
        
        model.fit(X, y)
        
        # Make predictions
        y_pred = model.predict(X)
        
        # Calculate metrics
        r2 = model.score(X, y)
        mse = np.mean((y - y_pred) ** 2)
        
        print(f"Learned coefficient: {model.coefficients_[0]:.6f} (error: {abs(model.coefficients_[0] - true_coeff):.6f})")
        print(f"Learned intercept: {model.intercept_:.6f} (error: {abs(model.intercept_ - true_intercept):.6f})")
        print(f"R² Score: {r2:.6f}")
        print(f"MSE: {mse:.6f}")
        
        # Visualize results
        model.visualize_predictions(X, y)
        if method == 'gradient_descent':
            model.visualize_training()


if __name__ == "__main__":
    demo_linear_regression()