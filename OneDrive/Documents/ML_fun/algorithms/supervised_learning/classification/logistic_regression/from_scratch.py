"""
Logistic Regression Implementation from Scratch

Educational implementation using only numpy for learning purposes.
Includes both binary and multiclass classification with visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Union
import warnings


class LogisticRegressionFromScratch:
    """
    Logistic Regression implemented from scratch for educational purposes.
    
    Supports both binary and multiclass classification using gradient descent
    optimization with extensive visualizations and mathematical explanations.
    """
    
    def __init__(self, learning_rate: float = 0.01, max_iterations: int = 1000, 
                 tolerance: float = 1e-6, fit_intercept: bool = True,
                 multi_class: str = 'ovr', solver: str = 'gradient_descent',
                 regularization: Optional[str] = None, C: float = 1.0):
        """
        Initialize Logistic Regression model.
        
        Args:
            learning_rate: Step size for gradient descent
            max_iterations: Maximum iterations for convergence
            tolerance: Convergence tolerance
            fit_intercept: Whether to fit intercept term
            multi_class: 'ovr' (one-vs-rest) or 'multinomial'
            solver: 'gradient_descent' or 'newton_raphson'
            regularization: None, 'l1', 'l2', or 'elasticnet'
            C: Inverse regularization strength
        """
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.fit_intercept = fit_intercept
        self.multi_class = multi_class
        self.solver = solver
        self.regularization = regularization
        self.C = C
        
        # Model parameters
        self.weights_ = None
        self.intercept_ = None
        self.classes_ = None
        self.n_classes_ = None
        
        # Training history
        self.cost_history_ = []
        self.weight_history_ = []
        self.is_fitted_ = False
        
    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function with numerical stability.
        
        σ(z) = 1 / (1 + e^(-z))
        """
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _softmax(self, z: np.ndarray) -> np.ndarray:
        """
        Softmax activation for multiclass classification.
        
        softmax(z_i) = e^(z_i) / Σ(e^(z_j))
        """
        # Numerical stability: subtract max
        z_stable = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_stable)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        """Add bias column to feature matrix."""
        return np.column_stack([np.ones(X.shape[0]), X])
    
    def _compute_cost(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
        """
        Compute logistic regression cost function.
        
        For binary: J = -(1/m) * Σ[y*log(h) + (1-y)*log(1-h)]
        For multiclass: J = -(1/m) * Σ[y*log(h)]
        """
        m = X.shape[0]
        
        if self.n_classes_ == 2:
            # Binary classification
            h = self._sigmoid(X @ weights)
            # Add small epsilon to prevent log(0)
            epsilon = 1e-15
            h = np.clip(h, epsilon, 1 - epsilon)
            cost = -(1/m) * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
        else:
            # Multiclass classification
            h = self._softmax(X @ weights)
            epsilon = 1e-15
            h = np.clip(h, epsilon, 1 - epsilon)
            cost = -(1/m) * np.sum(y * np.log(h))
        
        # Add regularization
        if self.regularization == 'l2':
            reg_term = (1 / (2 * self.C)) * np.sum(weights[1:] ** 2)  # Don't regularize intercept
            cost += reg_term
        elif self.regularization == 'l1':
            reg_term = (1 / self.C) * np.sum(np.abs(weights[1:]))
            cost += reg_term
        
        return cost
    
    def _compute_gradients(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        Compute gradients for logistic regression.
        
        ∇J = (1/m) * X^T * (h - y)
        """
        m = X.shape[0]
        
        if self.n_classes_ == 2:
            # Binary classification
            h = self._sigmoid(X @ weights)
            gradients = (1/m) * X.T @ (h - y)
        else:
            # Multiclass classification
            h = self._softmax(X @ weights)
            gradients = (1/m) * X.T @ (h - y)
        
        # Add regularization gradients
        if self.regularization == 'l2':
            reg_grad = np.zeros_like(weights)
            reg_grad[1:] = (1 / self.C) * weights[1:]  # Don't regularize intercept
            gradients += reg_grad
        elif self.regularization == 'l1':
            reg_grad = np.zeros_like(weights)
            reg_grad[1:] = (1 / self.C) * np.sign(weights[1:])
            gradients += reg_grad
        
        return gradients
    
    def _gradient_descent(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Optimize weights using gradient descent.
        """
        print("Using Gradient Descent optimization...")
        
        m, n = X.shape
        
        if self.n_classes_ == 2:
            # Binary classification
            weights = np.random.randn(n) * 0.01
        else:
            # Multiclass classification
            weights = np.random.randn(n, self.n_classes_) * 0.01
        
        print(f"Initial cost: {self._compute_cost(X, y, weights):.6f}")
        
        for iteration in range(self.max_iterations):
            # Compute cost and gradients
            cost = self._compute_cost(X, y, weights)
            gradients = self._compute_gradients(X, y, weights)
            
            # Store history
            self.cost_history_.append(cost)
            self.weight_history_.append(weights.copy())
            
            # Update weights
            weights_new = weights - self.learning_rate * gradients
            
            # Check convergence
            if iteration > 0:
                cost_change = abs(self.cost_history_[-2] - self.cost_history_[-1])
                if cost_change < self.tolerance:
                    print(f"Converged after {iteration + 1} iterations")
                    break
            
            weights = weights_new
            
            # Print progress
            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}: Cost = {cost:.6f}")
        
        print(f"Final cost: {self.cost_history_[-1]:.6f}")
        return weights
    
    def _prepare_target(self, y: np.ndarray) -> np.ndarray:
        """
        Prepare target variable for training.
        """
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        if self.n_classes_ == 2:
            # Binary classification: convert to 0/1
            y_binary = (y == self.classes_[1]).astype(int)
            return y_binary
        else:
            # Multiclass: one-hot encoding
            y_onehot = np.zeros((len(y), self.n_classes_))
            for i, class_label in enumerate(self.classes_):
                y_onehot[y == class_label, i] = 1
            return y_onehot
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionFromScratch':
        """
        Train the logistic regression model.
        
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
        
        print(f"Training Logistic Regression on {X.shape[0]} samples with {X.shape[1]} features")
        
        # Prepare target variable
        y_prepared = self._prepare_target(y)
        
        print(f"Classification type: {'Binary' if self.n_classes_ == 2 else 'Multiclass'}")
        print(f"Classes: {self.classes_}")
        
        # Add intercept term if requested
        if self.fit_intercept:
            X_with_intercept = self._add_intercept(X)
        else:
            X_with_intercept = X
        
        # Clear previous training history
        self.cost_history_ = []
        self.weight_history_ = []
        
        # Train model
        weights = self._gradient_descent(X_with_intercept, y_prepared)
        
        # Extract weights and intercept
        if self.fit_intercept:
            if self.n_classes_ == 2:
                self.intercept_ = weights[0]
                self.weights_ = weights[1:]
            else:
                self.intercept_ = weights[0, :]
                self.weights_ = weights[1:, :]
        else:
            self.intercept_ = 0
            self.weights_ = weights
        
        self.is_fitted_ = True
        
        print(f"Training completed!")
        if self.n_classes_ == 2:
            print(f"Intercept: {self.intercept_:.6f}")
            print(f"Weights: {self.weights_}")
        else:
            print(f"Intercept shape: {self.intercept_.shape}")
            print(f"Weights shape: {self.weights_.shape}")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Probabilities of shape (n_samples, n_classes)
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Add intercept if needed
        if self.fit_intercept:
            X = self._add_intercept(X)
        
        # Compute predictions
        if self.n_classes_ == 2:
            # Binary classification
            if self.fit_intercept:
                z = X @ np.concatenate([[self.intercept_], self.weights_])
            else:
                z = X @ self.weights_
            prob_positive = self._sigmoid(z)
            return np.column_stack([1 - prob_positive, prob_positive])
        else:
            # Multiclass classification
            if self.fit_intercept:
                weights_full = np.vstack([self.intercept_, self.weights_])
            else:
                weights_full = self.weights_
            z = X @ weights_full
            return self._softmax(z)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Predictions of shape (n_samples,)
        """
        probabilities = self.predict_proba(X)
        predicted_indices = np.argmax(probabilities, axis=1)
        return self.classes_[predicted_indices]
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def visualize_training(self, figsize: Tuple[int, int] = (15, 5)) -> None:
        """
        Visualize the training process.
        """
        if not self.cost_history_:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Plot 1: Cost function convergence
        axes[0].plot(self.cost_history_, 'b-', linewidth=2)
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Cost (Log-Likelihood)')
        axes[0].set_title('Cost Function Convergence')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_yscale('log')
        
        # Plot 2: Weight evolution (first few weights)
        if self.weight_history_ and self.n_classes_ == 2:
            weight_history = np.array(self.weight_history_)
            n_weights_to_show = min(3, weight_history.shape[1])
            for i in range(n_weights_to_show):
                axes[1].plot(weight_history[:, i], label=f'w_{i}', linewidth=2)
            axes[1].set_xlabel('Iteration')
            axes[1].set_ylabel('Weight Value')
            axes[1].set_title('Weight Evolution')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Learning rate analysis
        if len(self.cost_history_) > 10:
            cost_diff = np.diff(self.cost_history_)
            axes[2].plot(cost_diff, 'r-', linewidth=2)
            axes[2].set_xlabel('Iteration')
            axes[2].set_ylabel('Cost Change')
            axes[2].set_title('Cost Reduction Rate')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_decision_boundary(self, X: np.ndarray, y: np.ndarray, 
                                  feature_idx: Tuple[int, int] = (0, 1),
                                  figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Visualize decision boundary for 2D data.
        """
        if X.shape[1] < 2:
            print("Need at least 2 features for decision boundary visualization")
            return
        
        # Use only selected features
        X_2d = X[:, list(feature_idx)]
        
        # Create a mesh
        h = 0.02
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        # Create a temporary model with only 2 features
        temp_model = LogisticRegressionFromScratch(
            learning_rate=self.learning_rate,
            max_iterations=self.max_iterations
        )
        temp_model.fit(X_2d, y)
        
        # Make predictions on mesh
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        Z = temp_model.predict_proba(mesh_points)[:, 1]
        Z = Z.reshape(xx.shape)
        
        # Plot
        plt.figure(figsize=figsize)
        plt.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
        plt.colorbar(label='Probability')
        
        # Plot data points
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        plt.xlabel(f'Feature {feature_idx[0]}')
        plt.ylabel(f'Feature {feature_idx[1]}')
        plt.title('Logistic Regression Decision Boundary')
        plt.grid(True, alpha=0.3)
        
        # Add decision boundary line
        plt.contour(xx, yy, Z, levels=[0.5], colors='black', linestyles='--', linewidths=2)
        
        plt.show()


def demo_logistic_regression():
    """Demonstrate Logistic Regression with synthetic data."""
    print("=== Logistic Regression From Scratch Demo ===\n")
    
    # Generate binary classification data
    np.random.seed(42)
    n_samples = 200
    
    # Create two clusters
    X1 = np.random.randn(n_samples//2, 2) + [2, 2]
    X2 = np.random.randn(n_samples//2, 2) + [-2, -2]
    X = np.vstack([X1, X2])
    y = np.hstack([np.ones(n_samples//2), np.zeros(n_samples//2)])
    
    print(f"Generated binary classification data:")
    print(f"Samples: {n_samples}")
    print(f"Features: {X.shape[1]}")
    print(f"Classes: {np.unique(y)}")
    print()
    
    # Test binary classification
    print("--- Binary Classification ---")
    model_binary = LogisticRegressionFromScratch(
        learning_rate=0.1,
        max_iterations=1000,
        regularization='l2',
        C=1.0
    )
    
    model_binary.fit(X, y)
    
    # Make predictions
    y_pred = model_binary.predict(X)
    y_proba = model_binary.predict_proba(X)
    
    # Calculate metrics
    accuracy = model_binary.score(X, y)
    
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Sample predictions: {y_pred[:10]}")
    print(f"Sample probabilities: {y_proba[:5, 1]}")
    
    # Visualizations
    model_binary.visualize_training()
    model_binary.visualize_decision_boundary(X, y)
    
    # Test multiclass classification
    print("\n--- Multiclass Classification ---")
    
    # Generate 3-class data
    np.random.seed(42)
    X_multi = np.random.randn(300, 2)
    y_multi = np.zeros(300)
    
    # Class 0: circle around origin
    mask0 = (X_multi[:, 0]**2 + X_multi[:, 1]**2) < 1
    y_multi[mask0] = 0
    
    # Class 1: upper region
    mask1 = (X_multi[:, 1] > 1) & (~mask0)
    y_multi[mask1] = 1
    
    # Class 2: lower region
    mask2 = (X_multi[:, 1] < -1) & (~mask0)
    y_multi[mask2] = 2
    
    # Remove ambiguous points
    valid_mask = mask0 | mask1 | mask2
    X_multi = X_multi[valid_mask]
    y_multi = y_multi[valid_mask]
    
    model_multi = LogisticRegressionFromScratch(
        learning_rate=0.1,
        max_iterations=1000,
        multi_class='ovr'
    )
    
    model_multi.fit(X_multi, y_multi)
    
    accuracy_multi = model_multi.score(X_multi, y_multi)
    print(f"Multiclass Accuracy: {accuracy_multi:.6f}")
    
    # Visualize multiclass results
    model_multi.visualize_training()


if __name__ == "__main__":
    demo_logistic_regression()