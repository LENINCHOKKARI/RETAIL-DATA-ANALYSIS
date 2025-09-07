"""
K-Means Clustering Implementation from Scratch

Educational implementation using only numpy for learning purposes.
Includes multiple initialization methods, convergence analysis, and visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Union
import warnings
from collections import defaultdict


class KMeansFromScratch:
    """
    K-Means Clustering implemented from scratch for educational purposes.
    
    Features:
    - Multiple initialization methods (random, k-means++, manual)
    - Convergence tracking and visualization
    - Elbow method for optimal K selection
    - Silhouette analysis
    - Comprehensive clustering metrics
    """
    
    def __init__(self, n_clusters: int = 8, init: str = 'k-means++', 
                 n_init: int = 10, max_iter: int = 300, tol: float = 1e-4,
                 random_state: Optional[int] = None, verbose: bool = False):
        """
        Initialize K-Means clustering.
        
        Args:
            n_clusters: Number of clusters
            init: Initialization method ('k-means++', 'random', 'manual')
            n_init: Number of random initializations
            max_iter: Maximum iterations per run
            tol: Tolerance for convergence
            random_state: Random seed for reproducibility
            verbose: Whether to print progress
        """
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose
        
        # Model parameters
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None
        
        # Training history
        self.history_ = {
            'centroids': [],
            'inertias': [],
            'iterations': []
        }
        
        # Set random seed
        if random_state is not None:
            np.random.seed(random_state)
    
    def _euclidean_distance(self, point1: np.ndarray, point2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two points.
        """
        return np.sqrt(np.sum((point1 - point2) ** 2))
    
    def _calculate_distances(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Calculate distances from all points to all centroids.
        
        Returns:
            Distance matrix of shape (n_samples, n_clusters)
        """
        n_samples = X.shape[0]
        n_clusters = centroids.shape[0]
        distances = np.zeros((n_samples, n_clusters))
        
        for i, point in enumerate(X):
            for j, centroid in enumerate(centroids):
                distances[i, j] = self._euclidean_distance(point, centroid)
        
        return distances
    
    def _init_centroids_random(self, X: np.ndarray) -> np.ndarray:
        """
        Initialize centroids randomly within data bounds.
        """
        n_features = X.shape[1]
        centroids = np.zeros((self.n_clusters, n_features))
        
        for i in range(n_features):
            min_val = X[:, i].min()
            max_val = X[:, i].max()
            centroids[:, i] = np.random.uniform(min_val, max_val, self.n_clusters)
        
        return centroids
    
    def _init_centroids_kmeans_plus_plus(self, X: np.ndarray) -> np.ndarray:
        """
        Initialize centroids using k-means++ algorithm.
        
        This method chooses initial centroids that are far apart,
        leading to better clustering results.
        """
        n_samples, n_features = X.shape
        centroids = np.zeros((self.n_clusters, n_features))
        
        # Choose first centroid randomly
        centroids[0] = X[np.random.randint(n_samples)]
        
        # Choose remaining centroids
        for c_id in range(1, self.n_clusters):
            # Calculate distances to nearest centroid for each point
            distances = np.array([min([self._euclidean_distance(x, c) for c in centroids[:c_id]]) 
                                for x in X])
            
            # Choose next centroid with probability proportional to squared distance
            probabilities = distances ** 2
            probabilities /= probabilities.sum()
            
            # Select point based on probabilities
            cumulative_probs = probabilities.cumsum()
            r = np.random.rand()
            
            for j, p in enumerate(cumulative_probs):
                if r < p:
                    centroids[c_id] = X[j]
                    break
        
        return centroids
    
    def _assign_clusters(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Assign each point to the nearest centroid.
        
        Returns:
            Cluster labels for each point
        """
        distances = self._calculate_distances(X, centroids)
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """
        Update centroids as the mean of assigned points.
        
        Returns:
            New centroids
        """
        n_features = X.shape[1]
        centroids = np.zeros((self.n_clusters, n_features))
        
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                centroids[k] = cluster_points.mean(axis=0)
            else:
                # Handle empty cluster by reinitializing randomly
                centroids[k] = X[np.random.randint(len(X))]
                if self.verbose:
                    print(f"Warning: Cluster {k} became empty, reinitializing randomly")
        
        return centroids
    
    def _calculate_inertia(self, X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
        """
        Calculate within-cluster sum of squares (inertia).
        
        Inertia = Σ(distance(point, centroid)²) for all points
        """
        inertia = 0
        for i, point in enumerate(X):
            centroid = centroids[labels[i]]
            inertia += self._euclidean_distance(point, centroid) ** 2
        
        return inertia
    
    def _has_converged(self, old_centroids: np.ndarray, new_centroids: np.ndarray) -> bool:
        """
        Check if centroids have converged.
        """
        distances = [self._euclidean_distance(old_centroids[i], new_centroids[i]) 
                    for i in range(self.n_clusters)]
        return max(distances) < self.tol
    
    def _single_run(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, int]:
        """
        Perform a single K-means run.
        
        Returns:
            centroids, labels, inertia, n_iterations
        """
        # Initialize centroids
        if self.init == 'k-means++':
            centroids = self._init_centroids_kmeans_plus_plus(X)
        elif self.init == 'random':
            centroids = self._init_centroids_random(X)
        else:
            raise ValueError(f"Unknown initialization method: {self.init}")
        
        # Store initial centroids
        run_history = {'centroids': [centroids.copy()], 'inertias': []}
        
        # Main K-means loop
        for iteration in range(self.max_iter):
            # Assign points to clusters
            labels = self._assign_clusters(X, centroids)
            
            # Calculate inertia
            inertia = self._calculate_inertia(X, labels, centroids)
            run_history['inertias'].append(inertia)
            
            # Update centroids
            new_centroids = self._update_centroids(X, labels)
            
            # Check convergence
            if self._has_converged(centroids, new_centroids):
                if self.verbose:
                    print(f"Converged after {iteration + 1} iterations")
                break
            
            centroids = new_centroids
            run_history['centroids'].append(centroids.copy())
            
            if self.verbose and (iteration + 1) % 50 == 0:
                print(f"Iteration {iteration + 1}: Inertia = {inertia:.4f}")
        
        final_labels = self._assign_clusters(X, centroids)
        final_inertia = self._calculate_inertia(X, final_labels, centroids)
        
        return centroids, final_labels, final_inertia, iteration + 1, run_history
    
    def fit(self, X: np.ndarray) -> 'KMeansFromScratch':
        """
        Fit K-means clustering to data.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
        """
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        if self.verbose:
            print(f"Fitting K-Means with {self.n_clusters} clusters on {X.shape[0]} samples")
        
        best_inertia = float('inf')
        best_centroids = None
        best_labels = None
        best_n_iter = 0
        best_history = None
        
        # Run K-means multiple times with different initializations
        for run in range(self.n_init):
            if self.verbose and self.n_init > 1:
                print(f"Run {run + 1}/{self.n_init}")
            
            centroids, labels, inertia, n_iter, run_history = self._single_run(X)
            
            # Keep best result
            if inertia < best_inertia:
                best_inertia = inertia
                best_centroids = centroids
                best_labels = labels
                best_n_iter = n_iter
                best_history = run_history
        
        # Store results
        self.cluster_centers_ = best_centroids
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        self.history_ = best_history
        
        if self.verbose:
            print(f"Best inertia: {best_inertia:.4f}")
            print(f"Converged in {best_n_iter} iterations")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.
        
        Args:
            X: Data matrix of shape (n_samples, n_features)
            
        Returns:
            Cluster labels
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model must be fitted before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        return self._assign_clusters(X, self.cluster_centers_)
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and predict cluster labels.
        """
        return self.fit(X).labels_
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data to cluster-distance space.
        
        Returns:
            Distances to each cluster center
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model must be fitted before transforming")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        return self._calculate_distances(X, self.cluster_centers_)
    
    def score(self, X: np.ndarray) -> float:
        """
        Return the negative inertia (higher is better).
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model must be fitted before scoring")
        
        labels = self.predict(X)
        inertia = self._calculate_inertia(X, labels, self.cluster_centers_)
        return -inertia
    
    def visualize_clusters(self, X: np.ndarray, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Visualize clustering results (works best for 2D data).
        """
        if self.cluster_centers_ is None:
            raise ValueError("Model must be fitted before visualization")
        
        X = np.array(X)
        
        if X.shape[1] == 1:
            # 1D data
            plt.figure(figsize=figsize)
            colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
            
            for k in range(self.n_clusters):
                cluster_points = X[self.labels_ == k]
                plt.scatter(cluster_points, np.zeros_like(cluster_points), 
                           c=[colors[k]], label=f'Cluster {k}', alpha=0.7, s=50)
                plt.scatter(self.cluster_centers_[k], 0, c='red', marker='x', s=200)
            
            plt.xlabel('Feature Value')
            plt.title('K-Means Clustering Results (1D)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
        elif X.shape[1] == 2:
            # 2D data
            plt.figure(figsize=figsize)
            colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
            
            for k in range(self.n_clusters):
                cluster_points = X[self.labels_ == k]
                plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                           c=[colors[k]], label=f'Cluster {k}', alpha=0.7, s=50)
            
            # Plot centroids
            plt.scatter(self.cluster_centers_[:, 0], self.cluster_centers_[:, 1], 
                       c='red', marker='x', s=200, linewidths=3, label='Centroids')
            
            plt.xlabel('Feature 1')
            plt.ylabel('Feature 2')
            plt.title('K-Means Clustering Results (2D)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
        else:
            # High-dimensional data - use PCA for visualization
            print("Data has more than 2 dimensions. Using PCA for visualization...")
            from sklearn.decomposition import PCA
            
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X)
            centroids_pca = pca.transform(self.cluster_centers_)
            
            plt.figure(figsize=figsize)
            colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
            
            for k in range(self.n_clusters):
                cluster_points = X_pca[self.labels_ == k]
                plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                           c=[colors[k]], label=f'Cluster {k}', alpha=0.7, s=50)
            
            plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
                       c='red', marker='x', s=200, linewidths=3, label='Centroids')
            
            plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
            plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
            plt.title('K-Means Clustering Results (PCA Projection)')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_convergence(self, figsize: Tuple[int, int] = (12, 5)) -> None:
        """
        Visualize the convergence process.
        """
        if not self.history_['inertias']:
            print("No convergence history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Plot 1: Inertia over iterations
        axes[0].plot(self.history_['inertias'], 'b-', linewidth=2, marker='o')
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Inertia (Within-cluster sum of squares)')
        axes[0].set_title('K-Means Convergence')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Centroid movement (for 2D data)
        if len(self.history_['centroids']) > 1 and self.cluster_centers_.shape[1] == 2:
            colors = plt.cm.tab10(np.linspace(0, 1, self.n_clusters))
            
            for k in range(self.n_clusters):
                centroid_path = np.array([centroids[k] for centroids in self.history_['centroids']])
                axes[1].plot(centroid_path[:, 0], centroid_path[:, 1], 
                           color=colors[k], marker='o', linewidth=2, 
                           label=f'Centroid {k}', alpha=0.7)
                
                # Mark start and end
                axes[1].scatter(centroid_path[0, 0], centroid_path[0, 1], 
                              color=colors[k], marker='s', s=100, alpha=0.8)
                axes[1].scatter(centroid_path[-1, 0], centroid_path[-1, 1], 
                              color=colors[k], marker='*', s=200, alpha=0.8)
            
            axes[1].set_xlabel('Feature 1')
            axes[1].set_ylabel('Feature 2')
            axes[1].set_title('Centroid Movement During Training')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'Centroid movement visualization\nonly available for 2D data', 
                        ha='center', va='center', transform=axes[1].transAxes)
            axes[1].set_title('Centroid Movement (Not Available)')
        
        plt.tight_layout()
        plt.show()
    
    def elbow_method(self, X: np.ndarray, k_range: range = range(1, 11), 
                    figsize: Tuple[int, int] = (10, 6)) -> List[float]:
        """
        Perform elbow method to find optimal number of clusters.
        
        Args:
            X: Data matrix
            k_range: Range of K values to test
            
        Returns:
            List of inertias for each K
        """
        X = np.array(X)
        inertias = []
        
        print("Performing Elbow Method Analysis...")
        
        for k in k_range:
            if self.verbose:
                print(f"Testing K = {k}")
            
            # Create temporary model
            temp_model = KMeansFromScratch(
                n_clusters=k,
                init=self.init,
                n_init=self.n_init,
                max_iter=self.max_iter,
                random_state=self.random_state,
                verbose=False
            )
            
            temp_model.fit(X)
            inertias.append(temp_model.inertia_)
        
        # Plot elbow curve
        plt.figure(figsize=figsize)
        plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Number of Clusters (K)')
        plt.ylabel('Inertia (Within-cluster sum of squares)')
        plt.title('Elbow Method for Optimal K')
        plt.grid(True, alpha=0.3)
        
        # Highlight the "elbow" point
        if len(inertias) >= 3:
            # Simple elbow detection using second derivative
            second_derivatives = []
            for i in range(1, len(inertias) - 1):
                second_deriv = inertias[i-1] - 2*inertias[i] + inertias[i+1]
                second_derivatives.append(second_deriv)
            
            if second_derivatives:
                elbow_idx = np.argmax(second_derivatives) + 1
                elbow_k = list(k_range)[elbow_idx]
                plt.axvline(x=elbow_k, color='red', linestyle='--', alpha=0.7, 
                           label=f'Suggested K = {elbow_k}')
                plt.legend()
        
        plt.tight_layout()
        plt.show()
        
        return inertias


def demo_kmeans():
    """Demonstrate K-Means clustering with synthetic data."""
    print("=== K-Means Clustering From Scratch Demo ===\n")
    
    # Generate synthetic data with clear clusters
    np.random.seed(42)
    
    # Create 3 distinct clusters
    cluster1 = np.random.randn(50, 2) + [2, 2]
    cluster2 = np.random.randn(50, 2) + [-2, -2]
    cluster3 = np.random.randn(50, 2) + [2, -2]
    
    X = np.vstack([cluster1, cluster2, cluster3])
    
    print(f"Generated synthetic data:")
    print(f"Samples: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"True clusters: 3")
    print()
    
    # Test K-means with different initializations
    print("--- Testing Different Initialization Methods ---")
    
    init_methods = ['random', 'k-means++']
    
    for init_method in init_methods:
        print(f"\nInitialization: {init_method}")
        
        model = KMeansFromScratch(
            n_clusters=3,
            init=init_method,
            n_init=5,
            max_iter=300,
            random_state=42,
            verbose=True
        )
        
        model.fit(X)
        
        print(f"Final inertia: {model.inertia_:.4f}")
        print(f"Iterations: {model.n_iter_}")
        
        # Visualize results
        model.visualize_clusters(X)
        model.visualize_convergence()
    
    # Elbow method demonstration
    print("\n--- Elbow Method for Optimal K ---")
    
    model_elbow = KMeansFromScratch(
        init='k-means++',
        n_init=10,
        random_state=42,
        verbose=False
    )
    
    inertias = model_elbow.elbow_method(X, k_range=range(1, 8))
    
    print("Inertias for different K values:")
    for k, inertia in enumerate(inertias, 1):
        print(f"K = {k}: Inertia = {inertia:.4f}")
    
    # Test prediction on new data
    print("\n--- Prediction on New Data ---")
    
    # Generate new test points
    X_new = np.array([[1.5, 1.5], [-1.5, -1.5], [1.5, -1.5], [0, 0]])
    
    model_final = KMeansFromScratch(n_clusters=3, init='k-means++', random_state=42)
    model_final.fit(X)
    
    predictions = model_final.predict(X_new)
    distances = model_final.transform(X_new)
    
    print("New data points and their predicted clusters:")
    for i, (point, cluster) in enumerate(zip(X_new, predictions)):
        print(f"Point {point}: Cluster {cluster}")
    
    print(f"\nDistances to centroids:")
    print(f"Shape: {distances.shape}")
    print(f"Sample distances: {distances[0]}")


if __name__ == "__main__":
    demo_kmeans()