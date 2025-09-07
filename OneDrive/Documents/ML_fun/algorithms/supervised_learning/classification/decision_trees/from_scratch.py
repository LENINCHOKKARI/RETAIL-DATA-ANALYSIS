"""
Decision Tree Implementation from Scratch

Educational implementation using only numpy for learning purposes.
Supports both classification and regression with multiple splitting criteria.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union, Dict, Any, List, Tuple
from collections import Counter
import warnings


class Node:
    """
    Node class for decision tree structure.
    """
    def __init__(self, feature: Optional[int] = None, threshold: Optional[float] = None,
                 left: Optional['Node'] = None, right: Optional['Node'] = None,
                 value: Optional[Union[float, int]] = None, samples: int = 0,
                 impurity: float = 0.0, gain: float = 0.0):
        """
        Initialize tree node.
        
        Args:
            feature: Feature index for splitting
            threshold: Threshold value for splitting
            left: Left child node
            right: Right child node
            value: Prediction value (for leaf nodes)
            samples: Number of samples in this node
            impurity: Impurity measure of this node
            gain: Information gain from this split
        """
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.samples = samples
        self.impurity = impurity
        self.gain = gain
    
    def is_leaf(self) -> bool:
        """Check if node is a leaf."""
        return self.value is not None


class DecisionTreeFromScratch:
    """
    Decision Tree implemented from scratch for educational purposes.
    
    Supports both classification and regression with multiple splitting criteria,
    pruning techniques, and comprehensive visualizations.
    """
    
    def __init__(self, criterion: str = 'gini', max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 min_impurity_decrease: float = 0.0, max_features: Optional[Union[int, str]] = None,
                 random_state: Optional[int] = None, task: str = 'classification'):
        """
        Initialize Decision Tree.
        
        Args:
            criterion: Splitting criterion ('gini', 'entropy', 'mse', 'mae')
            max_depth: Maximum depth of tree
            min_samples_split: Minimum samples required to split
            min_samples_leaf: Minimum samples required in leaf
            min_impurity_decrease: Minimum impurity decrease for split
            max_features: Number of features to consider for best split
            random_state: Random seed
            task: 'classification' or 'regression'
        """
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state
        self.task = task
        
        # Model parameters
        self.tree_ = None
        self.n_features_ = None
        self.n_classes_ = None
        self.classes_ = None
        self.feature_importances_ = None
        
        # Training information
        self.max_depth_reached_ = 0 
        self.n_nodes_ = 0
        self.n_leaves_ = 0
        
        # Set random seed
        if random_state is not None:
            np.random.seed(random_state)
    
    def _validate_params(self):
        """Validate hyperparameters."""
        if self.task not in ['classification', 'regression']:
            raise ValueError("task must be 'classification' or 'regression'")
        
        if self.task == 'classification':
            if self.criterion not in ['gini', 'entropy']:
                raise ValueError("For classification, criterion must be 'gini' or 'entropy'")
        else:
            if self.criterion not in ['mse', 'mae']:
                raise ValueError("For regression, criterion must be 'mse' or 'mae'")
    
    def _gini_impurity(self, y: np.ndarray) -> float:
        """
        Calculate Gini impurity.
        
        Gini = 1 - Σ(p_i²) where p_i is probability of class i
        """
        if len(y) == 0:
            return 0.0
        
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)
    
    def _entropy(self, y: np.ndarray) -> float:
        """
        Calculate entropy.
        
        Entropy = -Σ(p_i * log2(p_i)) where p_i is probability of class i
        """
        if len(y) == 0:
            return 0.0
        
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        # Avoid log(0)
        probabilities = probabilities[probabilities > 0]
        return -np.sum(probabilities * np.log2(probabilities))
    
    def _mse(self, y: np.ndarray) -> float:
        """
        Calculate Mean Squared Error.
        
        MSE = (1/n) * Σ(y_i - ȳ)²
        """
        if len(y) == 0:
            return 0.0
        
        mean_y = np.mean(y)
        return np.mean((y - mean_y) ** 2)
    
    def _mae(self, y: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.
        
        MAE = (1/n) * Σ|y_i - median(y)|
        """
        if len(y) == 0:
            return 0.0
        
        median_y = np.median(y)
        return np.mean(np.abs(y - median_y))
    
    def _calculate_impurity(self, y: np.ndarray) -> float:
        """Calculate impurity based on criterion."""
        if self.criterion == 'gini':
            return self._gini_impurity(y)
        elif self.criterion == 'entropy':
            return self._entropy(y)
        elif self.criterion == 'mse':
            return self._mse(y)
        elif self.criterion == 'mae':
            return self._mae(y)
        else:
            raise ValueError(f"Unknown criterion: {self.criterion}")
    
    def _calculate_leaf_value(self, y: np.ndarray) -> Union[int, float]:
        """Calculate the value for a leaf node."""
        if self.task == 'classification':
            # Return most common class
            values, counts = np.unique(y, return_counts=True)
            return values[np.argmax(counts)]
        else:
            # Return mean for MSE, median for MAE
            if self.criterion == 'mse':
                return np.mean(y)
            else:  # MAE
                return np.median(y)
    
    def _information_gain(self, y: np.ndarray, left_y: np.ndarray, right_y: np.ndarray) -> float:
        """
        Calculate information gain from a split.
        
        Gain = Impurity(parent) - [weighted_avg * Impurity(children)]
        """
        if len(left_y) == 0 or len(right_y) == 0:
            return 0.0
        
        n = len(y)
        n_left, n_right = len(left_y), len(right_y)
        
        parent_impurity = self._calculate_impurity(y)
        left_impurity = self._calculate_impurity(left_y)
        right_impurity = self._calculate_impurity(right_y)
        
        weighted_impurity = (n_left / n) * left_impurity + (n_right / n) * right_impurity
        
        return parent_impurity - weighted_impurity
    
    def _get_feature_indices(self, n_features: int) -> np.ndarray:
        """Get feature indices to consider for splitting."""
        if self.max_features is None:
            return np.arange(n_features)
        
        if isinstance(self.max_features, int):
            max_features = min(self.max_features, n_features)
        elif self.max_features == 'sqrt':
            max_features = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            max_features = int(np.log2(n_features))
        else:
            max_features = n_features
        
        return np.random.choice(n_features, max_features, replace=False)
    
    def _find_best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[Optional[int], Optional[float], float]:
        """
        Find the best split for the given data.
        
        Returns:
            best_feature, best_threshold, best_gain
        """
        n_samples, n_features = X.shape
        
        if n_samples < self.min_samples_split:
            return None, None, 0.0
        
        best_gain = 0.0
        best_feature = None
        best_threshold = None
        
        # Get features to consider
        feature_indices = self._get_feature_indices(n_features)
        
        for feature_idx in feature_indices:
            # Get unique values for this feature
            feature_values = np.unique(X[:, feature_idx])
            
            # Try each unique value as a threshold
            for i in range(len(feature_values) - 1):
                threshold = (feature_values[i] + feature_values[i + 1]) / 2
                
                # Split data
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                left_y = y[left_mask]
                right_y = y[right_mask]
                
                # Check minimum samples constraint
                if len(left_y) < self.min_samples_leaf or len(right_y) < self.min_samples_leaf:
                    continue
                
                # Calculate information gain
                gain = self._information_gain(y, left_y, right_y)
                
                # Update best split if this is better
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:
        """
        Recursively build the decision tree.
        
        Args:
            X: Feature matrix
            y: Target vector
            depth: Current depth
            
        Returns:
            Root node of the tree
        """
        n_samples = len(y)
        impurity = self._calculate_impurity(y)
        
        # Update statistics
        self.n_nodes_ += 1
        self.max_depth_reached_ = max(self.max_depth_reached_, depth)
        
        # Create node
        node = Node(samples=n_samples, impurity=impurity)
        
        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or \
           impurity == 0.0:
            # Create leaf node
            node.value = self._calculate_leaf_value(y)
            self.n_leaves_ += 1
            return node
        
        # Find best split
        best_feature, best_threshold, best_gain = self._find_best_split(X, y)
        
        # Check if we found a valid split
        if best_feature is None or best_gain < self.min_impurity_decrease:
            # Create leaf node
            node.value = self._calculate_leaf_value(y)
            self.n_leaves_ += 1
            return node
        
        # Create internal node
        node.feature = best_feature
        node.threshold = best_threshold
        node.gain = best_gain
        
        # Split data
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask
        
        # Recursively build subtrees
        node.left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return node
    
    def _calculate_feature_importances(self, node: Node, n_samples: int) -> Dict[int, float]:
        """
        Calculate feature importances based on impurity decrease.
        """
        importances = {}
        
        if node.is_leaf():
            return importances
        
        # Calculate importance for this node
        importance = (node.samples / n_samples) * node.gain
        
        if node.feature not in importances:
            importances[node.feature] = 0.0
        importances[node.feature] += importance
        
        # Recursively calculate for children
        if node.left:
            left_importances = self._calculate_feature_importances(node.left, n_samples)
            for feature, imp in left_importances.items():
                if feature not in importances:
                    importances[feature] = 0.0
                importances[feature] += imp
        
        if node.right:
            right_importances = self._calculate_feature_importances(node.right, n_samples)
            for feature, imp in right_importances.items():
                if feature not in importances:
                    importances[feature] = 0.0
                importances[feature] += imp
        
        return importances
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DecisionTreeFromScratch':
        """
        Build the decision tree.
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
        """
        self._validate_params()
        
        X = np.array(X)
        y = np.array(y)
        
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        self.n_features_ = X.shape[1]
        
        if self.task == 'classification':
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
        
        print(f"Building {self.task} tree with {X.shape[0]} samples and {X.shape[1]} features")
        
        # Reset statistics
        self.n_nodes_ = 0
        self.n_leaves_ = 0
        self.max_depth_reached_ = 0
        
        # Build tree
        self.tree_ = self._build_tree(X, y)
        
        # Calculate feature importances
        importance_dict = self._calculate_feature_importances(self.tree_, len(y))
        self.feature_importances_ = np.zeros(self.n_features_)
        
        for feature, importance in importance_dict.items():
            self.feature_importances_[feature] = importance
        
        # Normalize importances
        if np.sum(self.feature_importances_) > 0:
            self.feature_importances_ /= np.sum(self.feature_importances_)
        
        print(f"Tree built successfully!")
        print(f"Nodes: {self.n_nodes_}, Leaves: {self.n_leaves_}, Max depth: {self.max_depth_reached_}")
        
        return self
    
    def _predict_sample(self, x: np.ndarray, node: Node) -> Union[int, float]:
        """
        Predict a single sample by traversing the tree.
        """
        if node.is_leaf():
            return node.value
        
        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Data of shape (n_samples, n_features)
            
        Returns:
            Predictions of shape (n_samples,)
        """
        if self.tree_ is None:
            raise ValueError("Tree must be fitted before making predictions")
        
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        predictions = []
        for x in X:
            pred = self._predict_sample(x, self.tree_)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (classification only).
        """
        if self.task != 'classification':
            raise ValueError("predict_proba only available for classification")
        
        # For simplicity, return one-hot encoded predictions
        # In a full implementation, this would track class distributions in leaves
        predictions = self.predict(X)
        n_samples = len(predictions)
        probabilities = np.zeros((n_samples, self.n_classes_))
        
        for i, pred in enumerate(predictions):
            class_idx = np.where(self.classes_ == pred)[0][0]
            probabilities[i, class_idx] = 1.0
        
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
    
    def visualize_tree(self, max_depth: int = 3, figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Visualize the decision tree structure.
        """
        if self.tree_ is None:
            print("Tree must be fitted before visualization")
            return
        
        fig, ax = plt.subplots(figsize=figsize)
        
        def plot_node(node: Node, x: float, y: float, width: float, depth: int):
            if depth > max_depth:
                return
            
            # Node styling
            if node.is_leaf():
                bbox_props = dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7)
                text = f"Leaf\\nValue: {node.value:.2f}\\nSamples: {node.samples}"
            else:
                bbox_props = dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7)
                text = f"Feature {node.feature}\\n<= {node.threshold:.2f}\\nSamples: {node.samples}\\nGain: {node.gain:.3f}"
            
            ax.text(x, y, text, ha='center', va='center', bbox=bbox_props, fontsize=8)
            
            # Draw children
            if not node.is_leaf() and depth < max_depth:
                child_width = width / 2
                child_y = y - 0.2
                
                # Left child
                left_x = x - width / 4
                ax.plot([x, left_x], [y - 0.05, child_y + 0.05], 'k-', alpha=0.6)
                plot_node(node.left, left_x, child_y, child_width, depth + 1)
                
                # Right child
                right_x = x + width / 4
                ax.plot([x, right_x], [y - 0.05, child_y + 0.05], 'k-', alpha=0.6)
                plot_node(node.right, right_x, child_y, child_width, depth + 1)
        
        # Start plotting from root
        plot_node(self.tree_, 0.5, 0.9, 1.0, 0)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f'Decision Tree Visualization (Max Depth: {max_depth})', fontsize=14, pad=20)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_feature_importance(self, feature_names: Optional[List[str]] = None,
                                   figsize: Tuple[int, int] = (10, 6)) -> None:
        """
        Visualize feature importances.
        """
        if self.feature_importances_ is None:
            print("Tree must be fitted before visualizing feature importance")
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
        plt.title('Feature Importance')
        plt.xticks(range(len(self.feature_importances_)), 
                  [feature_names[i] for i in indices], rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def demo_decision_tree():
    """Demonstrate Decision Tree with synthetic data."""
    print("=== Decision Tree From Scratch Demo ===\n")
    
    # Classification example
    print("--- Classification Example ---")
    
    np.random.seed(42)
    n_samples = 200
    
    # Generate classification data
    X_class = np.random.randn(n_samples, 4)
    # Create decision boundaries
    y_class = np.zeros(n_samples)
    y_class[(X_class[:, 0] > 0) & (X_class[:, 1] > 0)] = 1
    y_class[(X_class[:, 2] > 0) & (X_class[:, 3] < 0)] = 2
    
    print(f"Classification data: {X_class.shape[0]} samples, {X_class.shape[1]} features")
    print(f"Classes: {np.unique(y_class)}")
    
    # Test different criteria
    criteria = ['gini', 'entropy']
    
    for criterion in criteria:
        print(f"\n--- Criterion: {criterion} ---")
        
        tree_class = DecisionTreeFromScratch(
            criterion=criterion,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            task='classification',
            random_state=42
        )
        
        tree_class.fit(X_class, y_class)
        
        # Make predictions
        y_pred = tree_class.predict(X_class)
        accuracy = tree_class.score(X_class, y_class)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Tree statistics: {tree_class.n_nodes_} nodes, {tree_class.n_leaves_} leaves")
        
        # Visualizations
        tree_class.visualize_tree(max_depth=3)
        tree_class.visualize_feature_importance()
    
    # Regression example
    print("\n--- Regression Example ---")
    
    # Generate regression data
    X_reg = np.random.randn(n_samples, 3)
    y_reg = (X_reg[:, 0] ** 2 + X_reg[:, 1] * X_reg[:, 2] + 
             np.random.randn(n_samples) * 0.1)
    
    print(f"Regression data: {X_reg.shape[0]} samples, {X_reg.shape[1]} features")
    
    # Test different criteria
    reg_criteria = ['mse', 'mae']
    
    for criterion in reg_criteria:
        print(f"\n--- Criterion: {criterion} ---")
        
        tree_reg = DecisionTreeFromScratch(
            criterion=criterion,
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            task='regression',
            random_state=42
        )
        
        tree_reg.fit(X_reg, y_reg)
        
        # Make predictions
        y_pred_reg = tree_reg.predict(X_reg)
        r2_score = tree_reg.score(X_reg, y_reg)
        
        print(f"R² Score: {r2_score:.4f}")
        print(f"Tree statistics: {tree_reg.n_nodes_} nodes, {tree_reg.n_leaves_} leaves")
        
        # Visualizations
        tree_reg.visualize_tree(max_depth=3)
        tree_reg.visualize_feature_importance()


if __name__ == "__main__":
    demo_decision_tree()