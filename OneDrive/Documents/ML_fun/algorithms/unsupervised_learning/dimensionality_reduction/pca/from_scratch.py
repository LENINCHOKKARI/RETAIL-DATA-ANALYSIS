"""
Principal Component Analysis (PCA) Implementation from Scratch

Educational implementation using only numpy for learning purposes.
Includes eigenvalue decomposition, explained variance analysis, and comprehensive visualizations.
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import warnings


class PCAFromScratch:
    """
    Principal Component Analysis implemented from scratch for educational purposes.

    Features:
    - Eigenvalue decomposition approach
    - SVD approach for numerical stability
    - Explained variance analysis
    - Dimensionality reduction and reconstruction
    - Comprehensive visualizations (biplots, scree plots)
    - Both fit_transform and inverse_transform
    """

    def __init__(self, n_components: Optional[int] = None,
                 method: str = 'svd', whiten: bool = False,
                 random_state: Optional[int] = None):
        """
        Initialize PCA.

        Args:
            n_components: Number of components to keep. If None, keep all components
            method: 'svd' or 'eigen' for decomposition method
            whiten: Whether to whiten the components (unit variance)
            random_state: Random seed for reproducibility (not used in this deterministic implementation)
        """
        self.n_components = n_components
        self.method = method
        self.whiten = whiten
        self.random_state = random_state

        # Model parameters (set during fitting)
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.singular_values_ = None
        self.mean_ = None
        self.n_features_ = None
        self.n_samples_ = None

        # For reconstruction
        self._fitted = False

    def _validate_params(self):
        """Validate input parameters."""
        if self.method not in ['svd', 'eigen']:
            raise ValueError("method must be 'svd' or 'eigen'")

        if self.n_components is not None and self.n_components <= 0:
            raise ValueError("n_components must be a positive integer")

    def _center_data(self, X: np.ndarray) -> np.ndarray:
        """Center the data by subtracting the mean."""
        self.mean_ = np.mean(X, axis=0)
        return X - self.mean_

    def _svd_decomposition(self, X_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform SVD decomposition for PCA.

        For PCA: X = U * S * V^T
        Principal components are the columns of V (or rows of V^T)
        """
        # SVD: X = U * S * V^T
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        # Explained variance is proportional to squared singular values
        # The variance of the projected data is (S^2) / (n_samples - 1)
        explained_variance = (S ** 2) / (self.n_samples_ - 1)

        # Components are rows of V^T (the right singular vectors)
        components = Vt

        return components, explained_variance, S

    def _eigen_decomposition(self, X_centered: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform eigenvalue decomposition of covariance matrix for PCA.

        This is the classical approach but less numerically stable than SVD.
        """
        # Compute covariance matrix
        cov_matrix = np.cov(X_centered.T)

        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Sort by eigenvalues (descending order)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Components are eigenvectors (transposed to match SVD format)
        components = eigenvectors.T

        # Explained variance is the eigenvalues of the covariance matrix
        explained_variance = eigenvalues

        # Compute singular values from eigenvalues for consistency
        singular_values = np.sqrt(explained_variance * (self.n_samples_ - 1))

        return components, explained_variance, singular_values

    def fit(self, X: np.ndarray) -> 'PCAFromScratch':
        """
        Fit PCA to the data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            self: Fitted PCA object
        """
        self._validate_params()

        # Convert to numpy array and validate
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        self.n_samples_, self.n_features_ = X.shape

        # Set default n_components
        min_dim = min(self.n_samples_, self.n_features_)
        if self.n_components is None:
            self.n_components = min_dim
        elif self.n_components > min_dim:
            warnings.warn(f"n_components ({self.n_components}) is greater than "
                          f"min(n_samples, n_features) ({min_dim}). "
                          f"Setting n_components to {min_dim}")
            self.n_components = min_dim

        print(f"Fitting PCA with {self.n_components} components using {self.method} method")
        print(f"Input shape: {X.shape}")

        # Center the data
        X_centered = self._center_data(X)

        # Choose decomposition method
        if self.method == 'svd':
            components, explained_variance, singular_values = self._svd_decomposition(X_centered)
        else:  # eigen
            components, explained_variance, singular_values = self._eigen_decomposition(X_centered)

        # Keep only the requested number of components
        self.components_ = components[:self.n_components]
        self.explained_variance_ = explained_variance[:self.n_components]
        self.singular_values_ = singular_values[:self.n_components]

        # Calculate explained variance ratio
        total_variance = np.sum(explained_variance)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        
        self._fitted = True

        print(f"Explained variance ratio: {self.explained_variance_ratio_}")
        print(f"Cumulative explained variance: {np.cumsum(self.explained_variance_ratio_)}")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data to lower dimensional space.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            X_transformed: Transformed data of shape (n_samples, n_components)
        """
        if not self._fitted:
            raise RuntimeError("PCA must be fitted before transforming data")

        X = np.asarray(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"X has {X.shape[1]} features, but PCA was fitted with {self.n_features_}")

        # Center the data using the training mean
        X_centered = X - self.mean_

        # Project onto principal components
        X_transformed = X_centered @ self.components_.T

        # Whiten the data if requested
        if self.whiten:
            X_transformed /= np.sqrt(self.explained_variance_)

        return X_transformed

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit PCA and transform the data.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            X_transformed: Transformed data of shape (n_samples, n_components)
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        """
        Transform data back to original space.

        Args:
            X_transformed: Transformed data of shape (n_samples, n_components)

        Returns:
            X_reconstructed: Reconstructed data of shape (n_samples, n_features)
        """
        if not self._fitted:
            raise RuntimeError("PCA must be fitted before inverse transforming")

        X_transformed = np.asarray(X_transformed)
        if X_transformed.shape[1] != self.n_components:
            raise ValueError(f"X_transformed has {X_transformed.shape[1]} components, "
                             f"but PCA has {self.n_components}")
        
        # Un-whiten the data if it was whitened
        if self.whiten:
            X_transformed = X_transformed * np.sqrt(self.explained_variance_)

        # Reconstruct in original space
        X_reconstructed = X_transformed @ self.components_ + self.mean_

        return X_reconstructed

    def get_covariance(self) -> np.ndarray:
        """
        Compute data covariance with the generative model.

        Returns:
            Covariance matrix of shape (n_features, n_features)
        """
        if not self._fitted:
            raise RuntimeError("PCA must be fitted first")
        
        components = self.components_
        exp_var = self.explained_variance_
        
        # C = V.T * Lambda * V
        cov = components.T @ np.diag(exp_var) @ components
        
        return cov

    def score(self, X: np.ndarray) -> float:
        """
        Return the average log-likelihood of all samples.
        Note: This is a simplified proxy based on reconstruction error.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Negative mean squared error as a proxy for log-likelihood
        """
        X_transformed = self.transform(X)
        X_reconstructed = self.inverse_transform(X_transformed)

        # Reconstruction error as a proxy for likelihood
        mse = np.mean((X - X_reconstructed) ** 2)
        return -mse  # Negative because higher likelihood is better

    def plot_explained_variance(self, figsize: Tuple[int, int] = (12, 5)) -> None:
        """
        Plot explained variance and cumulative explained variance.
        """
        if not self._fitted:
            raise RuntimeError("PCA must be fitted first")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Individual explained variance (Scree Plot)
        ax1.bar(range(1, len(self.explained_variance_ratio_) + 1),
                self.explained_variance_ratio_, alpha=0.7, label='Individual')
        ax1.set_xlabel('Principal Component')
        ax1.set_ylabel('Explained Variance Ratio')
        ax1.set_title('Scree Plot')
        ax1.grid(True, alpha=0.3)

        # Cumulative explained variance
        cumsum = np.cumsum(self.explained_variance_ratio_)
        ax2.plot(range(1, len(cumsum) + 1), cumsum, 'bo-', linewidth=2, markersize=6, label='Cumulative')
        ax2.axhline(y=0.95, color='red', linestyle='--', alpha=0.7, label='95% Variance')
        ax2.axhline(y=0.90, color='orange', linestyle='--', alpha=0.7, label='90% Variance')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance Ratio')
        ax2.set_title('Cumulative Explained Variance')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.05)

        plt.tight_layout()
        plt.show()

        # Print summary
        print(f"\nExplained Variance Summary:")
        print(f"Total components: {len(self.explained_variance_ratio_)}")
        if cumsum[-1] > 0.90:
             print(f"Components for 90% variance: {np.argmax(cumsum >= 0.90) + 1}")
        if cumsum[-1] > 0.95:
             print(f"Components for 95% variance: {np.argmax(cumsum >= 0.95) + 1}")
        print(f"Total explained variance: {cumsum[-1]:.4f}")

    def plot_components(self, n_components_to_plot: int = 4,
                          feature_names: Optional[List[str]] = None,
                          figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Plot the principal components as heatmaps.
        """
        if not self._fitted:
            raise RuntimeError("PCA must be fitted first")

        n_plot = min(n_components_to_plot, self.n_components)
        
        fig, axes = plt.subplots(int(np.ceil(n_plot / 2)), 2, figsize=figsize, squeeze=False)
        axes = axes.ravel()

        for i in range(n_plot):
            component = self.components_[i].reshape(1, -1)
            im = axes[i].imshow(component, cmap='viridis', aspect='auto')
            axes[i].set_title(f'PC{i+1} (Var: {self.explained_variance_ratio_[i]:.3f})')
            axes[i].set_yticks([]) # No y-ticks needed for a single row

            if feature_names:
                axes[i].set_xticks(np.arange(len(feature_names)))
                axes[i].set_xticklabels(feature_names, rotation=45, ha='right')
            
            plt.colorbar(im, ax=axes[i], orientation='horizontal', pad=0.2)

        # Hide unused subplots
        for i in range(n_plot, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        plt.show()

    def plot_2d_projection(self, X: np.ndarray, y: Optional[np.ndarray] = None,
                           figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plot 2D projection of the data using first two principal components.
        """
        if not self._fitted:
            raise RuntimeError("PCA must be fitted first")

        if self.n_components < 2:
            raise ValueError("Need at least 2 components for 2D projection")

        X_transformed = self.transform(X)

        plt.figure(figsize=figsize)

        if y is not None:
            # Color by labels
            unique_labels = np.unique(y)
            colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

            for label, color in zip(unique_labels, colors):
                mask = (y == label)
                plt.scatter(X_transformed[mask, 0], X_transformed[mask, 1],
                            color=color, label=f'Class {label}', alpha=0.7, s=50,
                            edgecolor='k', linewidth=0.5)
            plt.legend()
        else:
            plt.scatter(X_transformed[:, 0], X_transformed[:, 1], alpha=0.7, s=50)

        plt.xlabel(f'PC1 ({self.explained_variance_ratio_[0]:.3f} variance)')
        plt.ylabel(f'PC2 ({self.explained_variance_ratio_[1]:.3f} variance)')
        plt.title('PCA 2D Projection')
        plt.grid(True, alpha=0.3)
        plt.show()


def demo_pca():
    """Demonstrate PCA with synthetic and real data."""
    print("=== PCA From Scratch Demo ===\n")

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 200

    # Create correlated data
    mean = [0, 0, 0, 0]
    cov = [[1, 0.8, 0.6, 0.4],
           [0.8, 1, 0.7, 0.5],
           [0.6, 0.7, 1, 0.6],
           [0.4, 0.5, 0.6, 1]]

    X = np.random.multivariate_normal(mean, cov, n_samples)

    print(f"Generated synthetic data: {X.shape}")
    print(f"Original data variance: {np.var(X, axis=0)}")
    print()

    # Test both methods
    methods = ['svd', 'eigen']

    for method in methods:
        print(f"--- Testing {method.upper()} Method ---")

        # Create PCA model with all components to show full variance plot
        pca = PCAFromScratch(n_components=None, method=method)
        
        # Fit and transform
        X_transformed = pca.fit_transform(X)

        # Reconstruct data using only 2 components
        pca.n_components = 2
        X_transformed_2d = pca.transform(X)
        X_reconstructed = pca.inverse_transform(X_transformed_2d)

        # Calculate reconstruction error
        reconstruction_error = np.mean((X - X_reconstructed) ** 2)

        print(f"\nReconstruction error (with 2 components): {reconstruction_error:.6f}")
        print(f"Score (with 2 components): {pca.score(X):.6f}")
        print()
        
        # Restore n_components for plotting
        pca.n_components = X.shape[1]

        # Visualizations
        pca.plot_explained_variance()
        pca.plot_2d_projection(X)

    # Test with real dataset
    try:
        from sklearn.datasets import load_iris
        print("\n--- Testing with Iris Dataset ---")

        iris = load_iris()
        X_iris, y_iris = iris.data, iris.target

        pca_iris = PCAFromScratch(n_components=2)
        X_iris_transformed = pca_iris.fit_transform(X_iris)

        print(f"Iris dataset: {X_iris.shape} -> {X_iris_transformed.shape}")

        # Re-fit with all components for a complete variance plot
        pca_iris_full = PCAFromScratch(n_components=None).fit(X_iris)
        pca_iris_full.plot_explained_variance()
        
        # Use the 2-component model for 2D plots
        pca_iris.plot_2d_projection(X_iris, y_iris)
        pca_iris.plot_components(feature_names=iris.feature_names)

    except ImportError:
        print("\nScikit-learn not available for Iris dataset demo")


if __name__ == "__main__":
    demo_pca()
