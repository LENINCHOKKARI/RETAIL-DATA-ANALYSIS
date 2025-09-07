"""
Random Forest Implementation from Scratch

Educational implementation using only numpy and our Decision Tree.
Includes bootstrap sampling, feature randomness, and out-of-bag evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union, List, Tuple, Dict, Any
import sys
import os

# Add the decision tree path
decision_tree_path = os.path.join(os.path.dirname(__file__), '../../classification/decision_trees')
sys.path.insert(0, decision_tree_path)

# Import with a different name to avoid conflicts
import importlib.util
spec = importlib.util.spec_from_file_location("decision_tree_module", 
                                             os.path.join(decision_tree_path, "from_scratch.py"))
decision_tree_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decision_tree_module)
DecisionTreeFromScratch = decision_tree_module.DecisionTreeFromScratch

from collections import Counter
import warnings


class RandomForestFromScratch:
    """
    Random Forest implemented from scratch for educational purposes.
    
    Features:
    - Bootstrap aggregating (bagging)
    - Random feature selection
    - Out-of-bag error estimation
    - Feature importance calculation
    - Both classification and regression
    """
    
    def __init__(self, n_estimators: int = 100, criterion: str = 'gini',
                 max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features: Union[str, int, float] = 'sqrt',
                 bootstrap: bool = True, oob_score: bool = False,
                 random_state: Optional[int] = None, n_jobs: Optional[int] = None,
                 task: str = 'classification', verbose: bool = False):
        """
        Initialize Random Forest.
        
        Args:
            n_estimators: Number of trees in the forest
            criterion: Splitting criterion for trees
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split
            min_samples_leaf: Minimum samples required in leaf
            max_features: Number of features to consider for best split
            bootstrap: Whether to use bootstrap sampling
            oob_score: Whether to calculate out-of-bag score
            random_state: Random seed
            n_jobs: Number of parallel jobs (not implemented)
            task: 'classification' or 'regression'
            verbose: Whether to print progress
        """
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.task = task
        self.verbose = verbose
        
        # Model parameters
        self.estimators_ = []
        self.feature_importances_ = None
        self.oob_score_ = None
        self.oob_prediction_ = None
        self.n_features_ = None
        self.n_classes_ = None
        self.classes_ = None
        
        # Bootstrap information
        self.estimators_samples_ = []  # Bootstrap indices for each tree
        self.estimators_features_ = []  # Feature indices for each tree
        
        # Set random seed
        if random_state is not None:
            np.random.seed(random_state)
    
    def _validate_params(self):
        """Validate hyperparameters."""
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        
        if self.task not in ['classification', 'regression']:
            raise ValueError("task must be 'classification' or 'regression'")
        
        if isinstance(self.max_features, str):
            if self.max_features not in ['sqrt', 'log2', 'auto']:
                raise ValueError("max_features string must be 'sqrt', 'log2', or 'auto'")
    
    def _get_max_features(self, n_features: int) -> int:
        """Calculate the number of features to use for each tree."""
        if isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        elif isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        elif self.max_features == 'sqrt' or self.max_features == 'auto':
            return max(1, int(np.sqrt(n_features)))
        elif self.max_features == 'log2':
            return max(1, int(np.log2(n_features)))
        else:
            return n_features
    
    def _bootstrap_sample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create a bootstrap sample of the data.
        
        Returns:
            X_bootstrap, y_bootstrap, bootstrap_indices
        """
        n_samples = X.shape[0]
        
        if self.bootstrap:
            # Sample with replacement
            bootstrap_indices = np.random.choice(n_samples, n_samples, replace=True)
        else:
            # Use all samples
            bootstrap_indices = np.arange(n_samples)
        
        X_bootstrap = X[bootstrap_indices]
        y_bootstrap = y[bootstrap_indices]
        
        return X_bootstrap, y_bootstrap, bootstrap_indices
    
    def _get_oob_indices(self, bootstrap_indices: np.ndarray, n_samples: int) -> np.ndarray:
        """Get out-of-bag indices (samples not in bootstrap)."""
        all_indices = set(range(n_samples))
        bootstrap_set = set(bootstrap_indices)
        oob_indices = list(all_indices - bootstrap_set)
        return np.array(oob_indices)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestFromScratch':
        """
        Build the random forest.
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
        """
        self._validate_params()
        
        X = np.array(X)
        y = np.array(y)
        
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        n_samples, n_features = X.shape
        self.n_features_ = n_features
        
        if self.task == 'classification':
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
        
        # Calculate max_features for trees
        max_features_per_tree = self._get_max_features(n_features)
        
        if self.verbose:
            print(f"Building Random Forest with {self.n_estimators} trees")
            print(f"Task: {self.task}")
            print(f"Max features per tree: {max_features_per_tree}")
            print(f"Bootstrap: {self.bootstrap}")
        
        # Initialize containers
        self.estimators_ = []
        self.estimators_samples_ = []
        self.estimators_features_ = []
        
        # For OOB score calculation
        if self.oob_score:
            oob_predictions = np.zeros((n_samples, self.n_classes_ if self.task == 'classification' else 1))
            oob_counts = np.zeros(n_samples)
        
        # Build trees
        for i in range(self.n_estimators):
            if self.verbose and (i + 1) % 10 == 0:
                print(f"Building tree {i + 1}/{self.n_estimators}")
            
            # Bootstrap sample
            X_bootstrap, y_bootstrap, bootstrap_indices = self._bootstrap_sample(X, y)
            
            # Create decision tree with random feature selection
            tree = DecisionTreeFromScratch(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features_per_tree,
                task=self.task,
                random_state=None  # Let each tree have different randomness
            )
            
            # Fit tree
            tree.fit(X_bootstrap, y_bootstrap)
            
            # Store tree and bootstrap info
            self.estimators_.append(tree)
            self.estimators_samples_.append(bootstrap_indices)
            
            # Calculate OOB predictions if requested
            if self.oob_score and self.bootstrap:
                oob_indices = self._get_oob_indices(bootstrap_indices, n_samples)
                
                if len(oob_indices) > 0:
                    if self.task == 'classification':
                        oob_pred = tree.predict(X[oob_indices])
                        for idx, pred in zip(oob_indices, oob_pred):
                            class_idx = np.where(self.classes_ == pred)[0][0]
                            oob_predictions[idx, class_idx] += 1
                            oob_counts[idx] += 1
                    else:
                        oob_pred = tree.predict(X[oob_indices])
                        for idx, pred in zip(oob_indices, oob_pred):
                            oob_predictions[idx, 0] += pred
                            oob_counts[idx] += 1
        
        # Calculate feature importances
        self._calculate_feature_importances()
        
        # Calculate OOB score
        if self.oob_score:
            self._calculate_oob_score(X, y, oob_predictions, oob_counts)
        
        if self.verbose:
            print(f"Random Forest built successfully!")
            print(f"Trees: {len(self.estimators_)}")
            if self.oob_score:
                print(f"OOB Score: {self.oob_score_:.4f}")
        
        return self
    
    def _calculate_feature_importances(self):
        """Calculate feature importances as average of tree importances."""
        if not self.estimators_:
            return
        
        importances = np.zeros(self.n_features_)
        
        for tree in self.estimators_:
            if tree.feature_importances_ is not None:
                importances += tree.feature_importances_
        
        # Average and normalize
        importances /= len(self.estimators_)
        if np.sum(importances) > 0:
            importances /= np.sum(importances)
        
        self.feature_importances_ = importances
    
    def _calculate_oob_score(self, X: np.ndarray, y: np.ndarray, 
                           oob_predictions: np.ndarray, oob_counts: np.ndarray):
        """Calculate out-of-bag score."""
        # Only use samples that were out-of-bag for at least one tree
        valid_oob = oob_counts > 0
        
        if not np.any(valid_oob):
            warnings.warn("No out-of-bag samples found. OOB score not calculated.")
            return
        
        if self.task == 'classification':
            # Get majority vote for each sample
            oob_pred = np.zeros(len(y))
            for i in range(len(y)):
                if oob_counts[i] > 0:
                    class_votes = oob_predictions[i] / oob_counts[i]
                    oob_pred[i] = self.classes_[np.argmax(class_votes)]
            
            # Calculate accuracy
            self.oob_score_ = np.mean(oob_pred[valid_oob] == y[valid_oob])
            self.oob_prediction_ = oob_pred
        else:
            # Average predictions for regression
            oob_pred = np.zeros(len(y))
            for i in range(len(y)):
                if oob_counts[i] > 0:
                    oob_pred[i] = oob_predictions[i, 0] / oob_counts[i]
            
            # Calculate R² score
            y_valid = y[valid_oob]
            pred_valid = oob_pred[valid_oob]
            ss_res = np.sum((y_valid - pred_valid) ** 2)
            ss_tot = np.sum((y_valid - np.mean(y_valid)) ** 2)
            self.oob_score_ = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
            self.oob_prediction_ = oob_pred
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the random forest.
        
        Args:
            X: Data of shape (n_samples, n_features)
            
        Returns:
            Predictions of shape (n_samples,)
        """
        if not self.estimators_:
            raise ValueError("Forest must be fitted before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        n_samples = X.shape[0]
        
        if self.task == 'classification':
            # Collect predictions from all trees
            all_predictions = np.zeros((n_samples, len(self.estimators_)))
            
            for i, tree in enumerate(self.estimators_):
                all_predictions[:, i] = tree.predict(X)
            
            # Majority vote
            predictions = np.zeros(n_samples)
            for i in range(n_samples):
                vote_counts = Counter(all_predictions[i])
                predictions[i] = vote_counts.most_common(1)[0][0]
            
            return predictions
        else:
            # Average predictions for regression
            all_predictions = np.zeros((n_samples, len(self.estimators_)))
            
            for i, tree in enumerate(self.estimators_):
                all_predictions[:, i] = tree.predict(X)
            
            return np.mean(all_predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (classification only).
        
        Args:
            X: Data of shape (n_samples, n_features)
            
        Returns:
            Probabilities of shape (n_samples, n_classes)
        """
        if self.task != 'classification':
            raise ValueError("predict_proba only available for classification")
        
        if not self.estimators_:
            raise ValueError("Forest must be fitted before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        n_samples = X.shape[0]
        probabilities = np.zeros((n_samples, self.n_classes_))
        
        # Collect predictions from all trees
        for tree in self.estimators_:
            tree_predictions = tree.predict(X)
            
            for i, pred in enumerate(tree_predictions):
                class_idx = np.where(self.classes_ == pred)[0][0]
                probabilities[i, class_idx] += 1
        
        # Normalize by number of trees
        probabilities /= len(self.estimators_)
        
        return probabilities
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy (classification) or R² score (regression).
        """
        predictions = self.predict(X)
        
        if self.task == 'classification':
            return np.mean(predictions == y)
        else:
            # R² score for regression
            ss_res = np.sum((y - predictions) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    
    def visualize_feature_importance(self, feature_names: Optional[List[str]] = None,
                                   figsize: Tuple[int, int] = (10, 6)) -> None:
        """
        Visualize feature importances.
        """
        if self.feature_importances_ is None:
            print("Forest must be fitted before visualizing feature importance")
            return
        
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(self.feature_importances_))]
        
        # Sort features by importance
        indices = np.argsort(self.feature_importances_)[::-1]
        
        plt.figure(figsize=figsize)
        plt.bar(range(len(self.feature_importances_)), 
                self.feature_importances_[indices], alpha=0.8)
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.title('Random Forest Feature Importance')
        plt.xticks(range(len(self.feature_importances_)), 
                  [feature_names[i] for i in indices], rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def visualize_oob_error(self, figsize: Tuple[int, int] = (10, 6)) -> None:
        """
        Visualize out-of-bag error as a function of number of trees.
        """
        if not self.oob_score:
            print("OOB score calculation was not enabled during fitting")
            return
        
        # This would require storing OOB error for each number of trees
        # For now, just show the final OOB score
        plt.figure(figsize=figsize)
        plt.text(0.5, 0.5, f'Final OOB Score: {self.oob_score_:.4f}', 
                ha='center', va='center', transform=plt.gca().transAxes,
                fontsize=16, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
        plt.title('Out-of-Bag Score')
        plt.axis('off')
        plt.show()
    
    def visualize_tree_diversity(self, X: np.ndarray, max_trees: int = 5,
                               figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Visualize predictions from individual trees to show diversity.
        """
        if not self.estimators_:
            print("Forest must be fitted before visualization")
            return
        
        if X.shape[1] != 2:
            print("Tree diversity visualization only works with 2D data")
            return
        
        n_trees_to_show = min(max_trees, len(self.estimators_))
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()
        
        # Create a mesh for decision boundary
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        
        # Show individual trees
        for i in range(n_trees_to_show):
            tree = self.estimators_[i]
            
            if self.task == 'classification':
                Z = tree.predict(mesh_points)
                Z = Z.reshape(xx.shape)
                
                axes[i].contourf(xx, yy, Z, alpha=0.8, cmap='RdYlBu')
                axes[i].set_title(f'Tree {i+1} Decision Boundary')
            else:
                Z = tree.predict(mesh_points)
                Z = Z.reshape(xx.shape)
                
                im = axes[i].contourf(xx, yy, Z, alpha=0.8, cmap='viridis')
                axes[i].set_title(f'Tree {i+1} Predictions')
                plt.colorbar(im, ax=axes[i])
            
            axes[i].set_xlabel('Feature 1')
            axes[i].set_ylabel('Feature 2')
        
        # Show ensemble prediction
        if self.task == 'classification':
            Z_ensemble = self.predict(mesh_points)
            Z_ensemble = Z_ensemble.reshape(xx.shape)
            
            axes[-1].contourf(xx, yy, Z_ensemble, alpha=0.8, cmap='RdYlBu')
            axes[-1].set_title('Ensemble Decision Boundary')
        else:
            Z_ensemble = self.predict(mesh_points)
            Z_ensemble = Z_ensemble.reshape(xx.shape)
            
            im = axes[-1].contourf(xx, yy, Z_ensemble, alpha=0.8, cmap='viridis')
            axes[-1].set_title('Ensemble Predictions')
            plt.colorbar(im, ax=axes[-1])
        
        axes[-1].set_xlabel('Feature 1')
        axes[-1].set_ylabel('Feature 2')
        
        plt.tight_layout()
        plt.show()


def demo_random_forest():
    """Demonstrate Random Forest with synthetic data."""
    print("=== Random Forest From Scratch Demo ===\n")
    
    # Classification example
    print("--- Classification Example ---")
    
    np.random.seed(42)
    n_samples = 300
    
    # Generate classification data with multiple clusters
    X_class = np.random.randn(n_samples, 4)
    y_class = np.zeros(n_samples)
    
    # Create complex decision boundaries
    y_class[(X_class[:, 0] > 0) & (X_class[:, 1] > 0)] = 1
    y_class[(X_class[:, 2] > 0.5) & (X_class[:, 3] < -0.5)] = 2
    y_class[(X_class[:, 0] < -0.5) & (X_class[:, 2] > 0)] = 1
    
    print(f"Classification data: {X_class.shape[0]} samples, {X_class.shape[1]} features")
    print(f"Classes: {np.unique(y_class)}")
    print(f"Class distribution: {Counter(y_class)}")
    
    # Compare single tree vs random forest
    print(f"\n--- Single Decision Tree vs Random Forest ---")
    
    # Single decision tree
    single_tree = DecisionTreeFromScratch(
        criterion='gini',
        max_depth=10,
        min_samples_split=5,
        task='classification',
        random_state=42
    )
    
    single_tree.fit(X_class, y_class)
    tree_accuracy = single_tree.score(X_class, y_class)
    
    print(f"Single Tree Accuracy: {tree_accuracy:.4f}")
    
    # Random Forest
    rf_class = RandomForestFromScratch(
        n_estimators=50,
        criterion='gini',
        max_depth=10,
        min_samples_split=5,
        max_features='sqrt',
        bootstrap=True,
        oob_score=True,
        random_state=42,
        task='classification',
        verbose=True
    )
    
    rf_class.fit(X_class, y_class)
    
    # Make predictions
    rf_predictions = rf_class.predict(X_class)
    rf_probabilities = rf_class.predict_proba(X_class)
    rf_accuracy = rf_class.score(X_class, y_class)
    
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
    print(f"Improvement: {rf_accuracy - tree_accuracy:.4f}")
    
    # Show feature importance
    rf_class.visualize_feature_importance()
    rf_class.visualize_oob_error()
    
    # Test different parameters
    print(f"\n--- Parameter Comparison ---")
    
    n_estimators_list = [10, 25, 50, 100]
    accuracies = []
    
    for n_est in n_estimators_list:
        rf_temp = RandomForestFromScratch(
            n_estimators=n_est,
            criterion='gini',
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            task='classification',
            verbose=False
        )
        
        rf_temp.fit(X_class, y_class)
        acc = rf_temp.score(X_class, y_class)
        accuracies.append(acc)
        
        print(f"n_estimators={n_est}: Accuracy={acc:.4f}")
    
    # Plot accuracy vs number of trees
    plt.figure(figsize=(10, 6))
    plt.plot(n_estimators_list, accuracies, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Trees')
    plt.ylabel('Accuracy')
    plt.title('Random Forest Accuracy vs Number of Trees')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Regression example
    print(f"\n--- Regression Example ---")
    
    # Generate regression data
    X_reg = np.random.randn(n_samples, 3)
    y_reg = (X_reg[:, 0] ** 2 + X_reg[:, 1] * X_reg[:, 2] + 
             0.5 * X_reg[:, 2] ** 2 + np.random.randn(n_samples) * 0.1)
    
    print(f"Regression data: {X_reg.shape[0]} samples, {X_reg.shape[1]} features")
    
    # Single tree vs Random Forest for regression
    single_tree_reg = DecisionTreeFromScratch(
        criterion='mse',
        max_depth=10,
        min_samples_split=5,
        task='regression',
        random_state=42
    )
    
    single_tree_reg.fit(X_reg, y_reg)
    tree_r2 = single_tree_reg.score(X_reg, y_reg)
    
    print(f"Single Tree R²: {tree_r2:.4f}")
    
    # Random Forest for regression
    rf_reg = RandomForestFromScratch(
        n_estimators=50,
        criterion='mse',
        max_depth=10,
        min_samples_split=5,
        max_features='sqrt',
        bootstrap=True,
        oob_score=True,
        random_state=42,
        task='regression',
        verbose=True
    )
    
    rf_reg.fit(X_reg, y_reg)
    rf_r2 = rf_reg.score(X_reg, y_reg)
    
    print(f"Random Forest R²: {rf_r2:.4f}")
    print(f"Improvement: {rf_r2 - tree_r2:.4f}")
    
    # Visualizations
    rf_reg.visualize_feature_importance()
    rf_reg.visualize_oob_error()
    
    # Test on 2D data for visualization
    print(f"\n--- 2D Visualization Example ---")
    
    # Generate 2D classification data
    X_2d = np.random.randn(200, 2)
    y_2d = ((X_2d[:, 0] ** 2 + X_2d[:, 1] ** 2) < 2).astype(int)
    
    rf_2d = RandomForestFromScratch(
        n_estimators=10,
        max_depth=5,
        max_features='sqrt',
        bootstrap=True,
        task='classification',
        random_state=42,
        verbose=False
    )
    
    rf_2d.fit(X_2d, y_2d)
    
    # Show tree diversity
    rf_2d.visualize_tree_diversity(X_2d, max_trees=5)


if __name__ == "__main__":
    demo_random_forest()