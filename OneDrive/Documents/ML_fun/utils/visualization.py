"""
Comprehensive Visualization Utilities for Machine Learning

Publication-quality plots and animations for algorithm demonstrations,
performance analysis, and data exploration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Ellipse
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import learning_curve, validation_curve
from typing import Optional, Tuple, List, Dict, Any, Union
import warnings

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class MLVisualizer:
    """
    Comprehensive visualization toolkit for machine learning algorithms.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        Initialize visualizer with default settings.
        
        Args:
            figsize: Default figure size
            dpi: Resolution for plots
        """
        self.figsize = figsize
        self.dpi = dpi
        self.colors = plt.cm.Set3(np.linspace(0, 1, 12))
    
    def plot_regression_results(self, 
                              X: np.ndarray, 
                              y_true: np.ndarray, 
                              y_pred: np.ndarray,
                              feature_names: Optional[List[str]] = None,
                              title: str = "Regression Results") -> plt.Figure:
        """
        Create comprehensive regression analysis plots.
        
        Args:
            X: Feature matrix
            y_true: True target values
            y_pred: Predicted values
            feature_names: Names of features
            title: Plot title
            
        Returns:
            matplotlib Figure object
        """
        fig = plt.figure(figsize=(15, 10), dpi=self.dpi)
        
        # Calculate residuals and metrics
        residuals = y_true - y_pred
        r2 = 1 - np.sum(residuals**2) / np.sum((y_true - np.mean(y_true))**2)
        mse = np.mean(residuals**2)
        mae = np.mean(np.abs(residuals))
        
        # Plot 1: Actual vs Predicted
        ax1 = plt.subplot(2, 3, 1)
        plt.scatter(y_true, y_pred, alpha=0.6, color='blue', s=50)
        
        # Perfect prediction line
        min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title('Actual vs Predicted')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add R² annotation
        plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax1.transAxes, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        # Plot 2: Residuals vs Predicted
        ax2 = plt.subplot(2, 3, 2)
        plt.scatter(y_pred, residuals, alpha=0.6, color='green', s=50)
        plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Residual Distribution
        ax3 = plt.subplot(2, 3, 3)
        plt.hist(residuals, bins=30, alpha=0.7, color='purple', density=True)
        
        # Overlay normal distribution
        mu, sigma = np.mean(residuals), np.std(residuals)
        x_norm = np.linspace(residuals.min(), residuals.max(), 100)
        y_norm = (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_norm - mu) / sigma)**2)
        plt.plot(x_norm, y_norm, 'r-', linewidth=2, label='Normal Distribution')
        
        plt.xlabel('Residuals')
        plt.ylabel('Density')
        plt.title('Residual Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Q-Q Plot
        ax4 = plt.subplot(2, 3, 4)
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=plt)
        plt.title('Q-Q Plot (Normality Check)')
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Feature Importance (if single feature) or Regression Line
        ax5 = plt.subplot(2, 3, 5)
        if X.shape[1] == 1:
            # Single feature - show regression line
            sorted_idx = np.argsort(X.flatten())
            plt.scatter(X.flatten(), y_true, alpha=0.6, color='blue', label='Actual', s=50)
            plt.plot(X.flatten()[sorted_idx], y_pred[sorted_idx], 'r-', linewidth=2, label='Predicted')
            plt.xlabel('Feature Value')
            plt.ylabel('Target Value')
            plt.title('Regression Line')
            plt.legend()
        else:
            # Multiple features - show feature correlation with target
            correlations = [np.corrcoef(X[:, i], y_true)[0, 1] for i in range(X.shape[1])]
            feature_labels = feature_names if feature_names else [f'Feature {i}' for i in range(X.shape[1])]
            
            bars = plt.bar(range(len(correlations)), correlations, color=self.colors[:len(correlations)])
            plt.xlabel('Features')
            plt.ylabel('Correlation with Target')
            plt.title('Feature-Target Correlations')
            plt.xticks(range(len(correlations)), feature_labels, rotation=45)
            
            # Add value labels on bars
            for bar, corr in zip(bars, correlations):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{corr:.3f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Performance Metrics Summary
        ax6 = plt.subplot(2, 3, 6)
        metrics = ['R²', 'MSE', 'MAE', 'RMSE']
        values = [r2, mse, mae, np.sqrt(mse)]
        
        # Normalize values for better visualization
        normalized_values = [r2, mse/np.max([mse, mae]), mae/np.max([mse, mae]), np.sqrt(mse)/np.max([mse, mae])]
        
        bars = plt.bar(metrics, normalized_values, color=['green', 'red', 'orange', 'purple'])
        plt.ylabel('Normalized Score')
        plt.title('Performance Metrics')
        
        # Add actual values as text
        for bar, metric, value in zip(bars, metrics, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.suptitle(title, fontsize=16, y=0.98)
        
        return fig
    
    def plot_classification_results(self,
                                  y_true: np.ndarray,
                                  y_pred: np.ndarray,
                                  y_prob: Optional[np.ndarray] = None,
                                  class_names: Optional[List[str]] = None,
                                  title: str = "Classification Results") -> plt.Figure:
        """
        Create comprehensive classification analysis plots.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (for ROC/PR curves)
            class_names: Names of classes
            title: Plot title
            
        Returns:
            matplotlib Figure object
        """
        fig = plt.figure(figsize=(15, 10), dpi=self.dpi)
        
        # Get unique classes
        classes = np.unique(y_true)
        n_classes = len(classes)
        
        if class_names is None:
            class_names = [f'Class {i}' for i in classes]
        
        # Plot 1: Confusion Matrix
        ax1 = plt.subplot(2, 3, 1)
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Normalized Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        # Plot 2: Classification Report Heatmap
        ax2 = plt.subplot(2, 3, 2)
        from sklearn.metrics import classification_report
        
        # Get classification metrics
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        
        # Create metrics matrix
        metrics_data = []
        metrics_labels = []
        for class_name in class_names:
            if str(classes[class_names.index(class_name)]) in report:
                class_metrics = report[str(classes[class_names.index(class_name)])]
                metrics_data.append([class_metrics['precision'], class_metrics['recall'], class_metrics['f1-score']])
                metrics_labels.append(class_name)
        
        if metrics_data:
            metrics_df = pd.DataFrame(metrics_data, columns=['Precision', 'Recall', 'F1-Score'], index=metrics_labels)
            sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='RdYlGn', vmin=0, vmax=1)
            plt.title('Classification Metrics by Class')
        
        # Plot 3: ROC Curve (for binary classification or one-vs-rest)
        ax3 = plt.subplot(2, 3, 3)
        if y_prob is not None and n_classes == 2:
            # Binary classification ROC
            fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1] if y_prob.ndim > 1 else y_prob)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend(loc="lower right")
        else:
            plt.text(0.5, 0.5, 'ROC Curve\n(Binary classification only)', 
                    ha='center', va='center', transform=ax3.transAxes)
            plt.title('ROC Curve')
        
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Precision-Recall Curve
        ax4 = plt.subplot(2, 3, 4)
        if y_prob is not None and n_classes == 2:
            precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1] if y_prob.ndim > 1 else y_prob)
            pr_auc = auc(recall, precision)
            
            plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.2f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve')
            plt.legend()
        else:
            plt.text(0.5, 0.5, 'PR Curve\n(Binary classification only)', 
                    ha='center', va='center', transform=ax4.transAxes)
            plt.title('Precision-Recall Curve')
        
        plt.grid(True, alpha=0.3)
        
        # Plot 5: Class Distribution
        ax5 = plt.subplot(2, 3, 5)
        unique_true, counts_true = np.unique(y_true, return_counts=True)
        unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
        
        x = np.arange(len(class_names))
        width = 0.35
        
        # Ensure all classes are represented
        true_counts = [counts_true[list(unique_true).index(i)] if i in unique_true else 0 for i in classes]
        pred_counts = [counts_pred[list(unique_pred).index(i)] if i in unique_pred else 0 for i in classes]
        
        plt.bar(x - width/2, true_counts, width, label='True', alpha=0.8)
        plt.bar(x + width/2, pred_counts, width, label='Predicted', alpha=0.8)
        
        plt.xlabel('Classes')
        plt.ylabel('Count')
        plt.title('Class Distribution')
        plt.xticks(x, class_names)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 6: Accuracy by Class
        ax6 = plt.subplot(2, 3, 6)
        class_accuracies = []
        for i, class_val in enumerate(classes):
            class_mask = (y_true == class_val)
            if np.sum(class_mask) > 0:
                class_acc = np.sum((y_true == y_pred) & class_mask) / np.sum(class_mask)
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0)
        
        bars = plt.bar(class_names, class_accuracies, color=self.colors[:len(class_names)])
        plt.ylabel('Accuracy')
        plt.title('Per-Class Accuracy')
        plt.xticks(rotation=45)
        
        # Add value labels
        for bar, acc in zip(bars, class_accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.suptitle(title, fontsize=16, y=0.98)
        
        return fig
    
    def plot_learning_curves(self,
                           estimator,
                           X: np.ndarray,
                           y: np.ndarray,
                           cv: int = 5,
                           train_sizes: Optional[np.ndarray] = None,
                           title: str = "Learning Curves") -> plt.Figure:
        """
        Plot learning curves to analyze bias-variance tradeoff.
        
        Args:
            estimator: ML model with fit/predict methods
            X: Feature matrix
            y: Target vector
            cv: Cross-validation folds
            train_sizes: Training set sizes to evaluate
            title: Plot title
            
        Returns:
            matplotlib Figure object
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize, dpi=self.dpi)
        
        # Learning curves
        train_sizes_abs, train_scores, val_scores = learning_curve(
            estimator, X, y, cv=cv, train_sizes=train_sizes, 
            scoring='neg_mean_squared_error' if hasattr(estimator, 'predict') else 'accuracy'
        )
        
        # Convert to positive scores if MSE
        if np.all(train_scores <= 0):
            train_scores = -train_scores
            val_scores = -val_scores
            score_label = 'Mean Squared Error'
        else:
            score_label = 'Accuracy'
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot learning curves
        ax1.plot(train_sizes_abs, train_mean, 'o-', color='blue', label='Training Score')
        ax1.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        
        ax1.plot(train_sizes_abs, val_mean, 'o-', color='red', label='Validation Score')
        ax1.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        ax1.set_xlabel('Training Set Size')
        ax1.set_ylabel(score_label)
        ax1.set_title('Learning Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bias-Variance Analysis
        bias = val_mean[-1] - train_mean[-1]  # Approximation
        variance = np.mean(val_std)  # Approximation
        
        ax2.bar(['Bias', 'Variance'], [abs(bias), variance], color=['orange', 'green'])
        ax2.set_ylabel('Score Difference')
        ax2.set_title('Bias-Variance Analysis')
        ax2.grid(True, alpha=0.3)
        
        # Add interpretation text
        if bias > 0.1:
            interpretation = "High Bias (Underfitting)"
        elif variance > 0.1:
            interpretation = "High Variance (Overfitting)"
        else:
            interpretation = "Good Bias-Variance Balance"
        
        ax2.text(0.5, 0.95, interpretation, transform=ax2.transAxes, ha='center', va='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        plt.tight_layout()
        plt.suptitle(title, fontsize=16, y=0.98)
        
        return fig
    
    def plot_validation_curves(self,
                             estimator,
                             X: np.ndarray,
                             y: np.ndarray,
                             param_name: str,
                             param_range: np.ndarray,
                             cv: int = 5,
                             title: str = "Validation Curves") -> plt.Figure:
        """
        Plot validation curves for hyperparameter tuning.
        
        Args:
            estimator: ML model
            X: Feature matrix
            y: Target vector
            param_name: Parameter to vary
            param_range: Range of parameter values
            cv: Cross-validation folds
            title: Plot title
            
        Returns:
            matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        train_scores, val_scores = validation_curve(
            estimator, X, y, param_name=param_name, param_range=param_range, cv=cv
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        ax.semilogx(param_range, train_mean, 'o-', color='blue', label='Training Score')
        ax.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
        
        ax.semilogx(param_range, val_mean, 'o-', color='red', label='Validation Score')
        ax.fill_between(param_range, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
        
        # Mark optimal parameter
        optimal_idx = np.argmax(val_mean)
        optimal_param = param_range[optimal_idx]
        ax.axvline(x=optimal_param, color='green', linestyle='--', 
                  label=f'Optimal {param_name} = {optimal_param:.4f}')
        
        ax.set_xlabel(param_name)
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def animate_gradient_descent(self,
                               cost_history: List[float],
                               param_history: Optional[List[np.ndarray]] = None,
                               title: str = "Gradient Descent Animation") -> FuncAnimation:
        """
        Create animation of gradient descent convergence.
        
        Args:
            cost_history: History of cost function values
            param_history: History of parameter values (optional)
            title: Animation title
            
        Returns:
            matplotlib FuncAnimation object
        """
        fig, axes = plt.subplots(1, 2 if param_history else 1, figsize=(15, 6), dpi=self.dpi)
        
        if param_history is None:
            axes = [axes]
        
        def animate(frame):
            # Clear axes
            for ax in axes:
                ax.clear()
            
            # Plot cost history up to current frame
            current_costs = cost_history[:frame+1]
            axes[0].plot(current_costs, 'b-', linewidth=2)
            axes[0].scatter(frame, cost_history[frame], color='red', s=100, zorder=5)
            axes[0].set_xlabel('Iteration')
            axes[0].set_ylabel('Cost')
            axes[0].set_title(f'Cost Function (Iteration {frame})')
            axes[0].grid(True, alpha=0.3)
            
            # Add cost value annotation
            axes[0].text(0.02, 0.98, f'Cost: {cost_history[frame]:.6f}', 
                        transform=axes[0].transAxes, va='top',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
            
            # Plot parameter evolution if available
            if param_history and len(axes) > 1:
                param_array = np.array(param_history[:frame+1])
                if param_array.shape[1] >= 2:
                    axes[1].plot(param_array[:, 0], param_array[:, 1], 'g-', alpha=0.7)
                    axes[1].scatter(param_array[frame, 0], param_array[frame, 1], 
                                  color='red', s=100, zorder=5)
                    axes[1].set_xlabel('Parameter 1')
                    axes[1].set_ylabel('Parameter 2')
                    axes[1].set_title('Parameter Space Trajectory')
                    axes[1].grid(True, alpha=0.3)
        
        # Create animation
        anim = FuncAnimation(fig, animate, frames=len(cost_history), 
                           interval=100, repeat=True, blit=False)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        return anim


# Convenience functions
def plot_dataset_overview(X: np.ndarray, 
                         y: np.ndarray, 
                         feature_names: Optional[List[str]] = None,
                         target_name: str = "Target") -> plt.Figure:
    """
    Create comprehensive dataset overview plots.
    
    Args:
        X: Feature matrix
        y: Target vector
        feature_names: Names of features
        target_name: Name of target variable
        
    Returns:
        matplotlib Figure object
    """
    visualizer = MLVisualizer()
    
    n_features = X.shape[1]
    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(n_features)]
    
    # Determine layout based on number of features
    if n_features <= 4:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
    
    # Plot 1: Target distribution
    axes[0].hist(y, bins=30, alpha=0.7, color='blue', density=True)
    axes[0].set_xlabel(target_name)
    axes[0].set_ylabel('Density')
    axes[0].set_title(f'{target_name} Distribution')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Feature correlations
    if n_features > 1:
        corr_matrix = np.corrcoef(X.T)
        im = axes[1].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1].set_xticks(range(n_features))
        axes[1].set_yticks(range(n_features))
        axes[1].set_xticklabels(feature_names, rotation=45)
        axes[1].set_yticklabels(feature_names)
        axes[1].set_title('Feature Correlations')
        plt.colorbar(im, ax=axes[1])
    else:
        axes[1].text(0.5, 0.5, 'Single Feature\nNo Correlations', 
                    ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Feature Correlations')
    
    # Plot 3-6: Individual feature distributions and relationships
    for i in range(min(4, n_features)):
        ax_idx = i + 2
        if ax_idx < len(axes):
            # Feature distribution
            axes[ax_idx].hist(X[:, i], bins=30, alpha=0.7, color=visualizer.colors[i])
            axes[ax_idx].set_xlabel(feature_names[i])
            axes[ax_idx].set_ylabel('Frequency')
            axes[ax_idx].set_title(f'{feature_names[i]} Distribution')
            axes[ax_idx].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(min(6, 2 + n_features), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.suptitle('Dataset Overview', fontsize=16, y=0.98)
    
    return fig


def save_plot(fig: plt.Figure, filename: str, dpi: int = 300, bbox_inches: str = 'tight'):
    """
    Save plot with publication-quality settings.
    
    Args:
        fig: matplotlib Figure object
        filename: Output filename
        dpi: Resolution
        bbox_inches: Bounding box setting
    """
    fig.savefig(filename, dpi=dpi, bbox_inches=bbox_inches, 
                facecolor='white', edgecolor='none')
    print(f"Plot saved as {filename}")


if __name__ == "__main__":
    # Demo visualization capabilities
    from sklearn.datasets import make_regression, make_classification
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestClassifier
    
    print("=== ML Visualization Demo ===")
    
    # Demo regression visualization
    X_reg, y_reg = make_regression(n_samples=100, n_features=2, noise=0.1, random_state=42)
    model_reg = LinearRegression()
    model_reg.fit(X_reg, y_reg)
    y_pred_reg = model_reg.predict(X_reg)
    
    visualizer = MLVisualizer()
    fig_reg = visualizer.plot_regression_results(X_reg, y_reg, y_pred_reg, 
                                               feature_names=['Feature 1', 'Feature 2'])
    plt.show()
    
    # Demo classification visualization
    X_clf, y_clf = make_classification(n_samples=200, n_features=2, n_redundant=0, 
                                      n_informative=2, n_clusters_per_class=1, random_state=42)
    model_clf = RandomForestClassifier(random_state=42)
    model_clf.fit(X_clf, y_clf)
    y_pred_clf = model_clf.predict(X_clf)
    y_prob_clf = model_clf.predict_proba(X_clf)
    
    fig_clf = visualizer.plot_classification_results(y_clf, y_pred_clf, y_prob_clf,
                                                   class_names=['Class 0', 'Class 1'])
    plt.show()
    
    print("Visualization demo completed!")