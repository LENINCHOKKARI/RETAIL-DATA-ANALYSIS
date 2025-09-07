"""
Quick PCA Test - No Plots for Fast Execution
"""

import numpy as np
import sys
import os
sys.path.append(os.path.dirname(__file__))

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Import the classes directly
exec(open('from_scratch.py').read())
exec(open('professional.py').read())

def quick_pca_test():
    """Quick test of PCA implementations without plots."""
    print("=== Quick PCA Test ===\n")
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 100
    
    # Create correlated data
    mean = [0, 0, 0, 0]
    cov = [[1, 0.8, 0.6, 0.4],
           [0.8, 1, 0.7, 0.5],
           [0.6, 0.7, 1, 0.6],
           [0.4, 0.5, 0.6, 1]]
    
    X = np.random.multivariate_normal(mean, cov, n_samples)
    
    print(f"Generated data: {X.shape}")
    print(f"Original variance: {np.var(X, axis=0)}")
    print()
    
    # Test from-scratch implementations
    print("--- From-Scratch PCA ---")
    methods = ['svd', 'eigen']
    
    for method in methods:
        pca = PCAFromScratch(n_components=2, method=method)
        X_transformed = pca.fit_transform(X)
        X_reconstructed = pca.inverse_transform(X_transformed)
        
        reconstruction_error = np.mean((X - X_reconstructed) ** 2)
        
        print(f"{method.upper()}:")
        print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
        print(f"  Cumulative variance: {np.cumsum(pca.explained_variance_ratio_)}")
        print(f"  Reconstruction error: {reconstruction_error:.6f}")
        print(f"  Score: {pca.score(X):.6f}")
        print()
    
    # Test professional implementation
    print("--- Professional PCA ---")
    pca_pro = PCAProfessional(n_components=2)
    X_transformed_pro = pca_pro.fit_transform(X)
    X_reconstructed_pro = pca_pro.inverse_transform(X_transformed_pro)
    
    reconstruction_error_pro = np.mean((X - X_reconstructed_pro) ** 2)
    summary = pca_pro.get_component_summary()
    
    print(f"Explained variance ratio: {pca_pro.explained_variance_ratio_}")
    print(f"Total variance explained: {summary['total_variance_explained']:.6f}")
    print(f"Reconstruction error: {reconstruction_error_pro:.6f}")
    print(f"Score: {pca_pro.score(X):.6f}")
    
    # Test with Iris dataset
    try:
        from sklearn.datasets import load_iris
        print("\n--- Iris Dataset Test ---")
        
        iris = load_iris()
        X_iris, y_iris = iris.data, iris.target
        
        pca_iris = PCAFromScratch(n_components=2)
        X_iris_transformed = pca_iris.fit_transform(X_iris)
        
        print(f"Iris: {X_iris.shape} -> {X_iris_transformed.shape}")
        print(f"Explained variance: {pca_iris.explained_variance_ratio_}")
        print(f"Total variance: {np.sum(pca_iris.explained_variance_ratio_):.6f}")
        
    except ImportError:
        print("Scikit-learn not available")
    
    print("\n✅ All PCA tests completed successfully!")

if __name__ == "__main__":
    quick_pca_test()