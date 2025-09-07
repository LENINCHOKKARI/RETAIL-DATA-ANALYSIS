"""
Comprehensive Metrics and Evaluation Utilities

Implementation of various machine learning metrics from scratch with
detailed explanations and statistical significance testing.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, List, Union
from scipy import stats
import warnings


class RegressionMetrics:
    """
    Comprehensive regression metrics with statistical analysis.
    """
    
    @staticmethod
    def r2_score(y_true: np.ndarray, y_pred: np.ndarray, 
                 adjusted: bool = False, n_features: Optional[int] = None) -> float:
        """
        Calculate R² (coefficient of determination) score.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            adjusted: Whether to calculate adjusted R²
            n_features: Number of features (required for adjusted R²)
            
        Returns:
            R² score (0 to 1, higher is better)
        """
        ss_res = np.sum((y_true - y_pred) ** 2)  # Residual sum of squares
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)  # Total sum of squares
        
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        
        r2 = 1 - (ss_res / ss_tot)
        
        if adjusted and n_features is not None:
            n = len(y_true)
            if n > n_features + 1:
                r2_adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
                return r2_adj
        
        return r2
    
    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Squared Error."""
        return np.mean((y_true - y_pred) ** 2)
    
    @staticmethod
    def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Squared Error."""
        return np.sqrt(RegressionMetrics.mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Error."""
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        # Avoid division by zero
        mask = y_true != 0
        if not np.any(mask):
            return np.inf
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def explained_variance_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Explained Variance Score."""
        var_y = np.var(y_true)
        if var_y == 0:
            return 1.0 if np.var(y_pred) == 0 else 0.0
        
        return 1 - np.var(y_true - y_pred) / var_y
    
    @staticmethod
    def max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Maximum Error."""
        return np.max(np.abs(y_true - y_pred))
    
    @staticmethod
    def median_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Median Absolute Error."""
        return np.median(np.abs(y_true - y_pred))
    
    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                            n_features: Optional[int] = None) -> Dict[str, float]:
        """
        Calculate all regression metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            n_features: Number of features (for adjusted R²)
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {
            'r2_score': RegressionMetrics.r2_score(y_true, y_pred),
            'mse': RegressionMetrics.mean_squared_error(y_true, y_pred),
            'rmse': RegressionMetrics.root_mean_squared_error(y_true, y_pred),
            'mae': RegressionMetrics.mean_absolute_error(y_true, y_pred),
            'mape': RegressionMetrics.mean_absolute_percentage_error(y_true, y_pred),
            'explained_variance': RegressionMetrics.explained_variance_score(y_true, y_pred),
            'max_error': RegressionMetrics.max_error(y_true, y_pred),
            'median_ae': RegressionMetrics.median_absolute_error(y_true, y_pred)
        }
        
        if n_features is not None:
            metrics['adjusted_r2'] = RegressionMetrics.r2_score(y_true, y_pred, 
                                                               adjusted=True, n_features=n_features)
        
        return metrics


class ClassificationMetrics:
    """
    Comprehensive classification metrics with multi-class support.
    """
    
    @staticmethod
    def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate accuracy score."""
        return np.mean(y_true == y_pred)
    
    @staticmethod
    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                        labels: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Calculate confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: List of labels to index the matrix
            
        Returns:
            Confusion matrix of shape (n_classes, n_classes)
        """
        if labels is None:
            labels = np.unique(np.concatenate([y_true, y_pred]))
        
        n_labels = len(labels)
        label_to_ind = {label: i for i, label in enumerate(labels)}
        
        cm = np.zeros((n_labels, n_labels), dtype=int)
        
        for true_label, pred_label in zip(y_true, y_pred):
            if true_label in label_to_ind and pred_label in label_to_ind:
                cm[label_to_ind[true_label], label_to_ind[pred_label]] += 1
        
        return cm
    
    @staticmethod
    def precision_recall_fscore(y_true: np.ndarray, y_pred: np.ndarray, 
                               average: str = 'macro', 
                               labels: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
        """
        Calculate precision, recall, and F1-score.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging strategy ('macro', 'micro', 'weighted', 'binary')
            labels: Labels to include in calculation
            
        Returns:
            Tuple of (precision, recall, f1_score)
        """
        if labels is None:
            labels = np.unique(np.concatenate([y_true, y_pred]))
        
        cm = ClassificationMetrics.confusion_matrix(y_true, y_pred, labels)
        
        # Calculate per-class metrics
        precisions = []
        recalls = []
        f1_scores = []
        
        for i in range(len(labels)):
            tp = cm[i, i]
            fp = np.sum(cm[:, i]) - tp
            fn = np.sum(cm[i, :]) - tp
            
            # Precision
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            precisions.append(precision)
            
            # Recall
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            recalls.append(recall)
            
            # F1-score
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            f1_scores.append(f1)
        
        # Apply averaging
        if average == 'macro':
            return np.mean(precisions), np.mean(recalls), np.mean(f1_scores)
        elif average == 'micro':
            # Micro-averaging
            tp_total = np.sum([cm[i, i] for i in range(len(labels))])
            fp_total = np.sum(cm) - tp_total - np.sum([np.sum(cm[i, :]) - cm[i, i] for i in range(len(labels))])
            fn_total = np.sum([np.sum(cm[i, :]) - cm[i, i] for i in range(len(labels))])
            
            precision_micro = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
            recall_micro = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
            f1_micro = 2 * (precision_micro * recall_micro) / (precision_micro + recall_micro) if (precision_micro + recall_micro) > 0 else 0.0
            
            return precision_micro, recall_micro, f1_micro
        elif average == 'weighted':
            # Weighted by support (number of true instances for each label)
            supports = [np.sum(cm[i, :]) for i in range(len(labels))]
            total_support = np.sum(supports)
            
            if total_support == 0:
                return 0.0, 0.0, 0.0
            
            weights = [support / total_support for support in supports]
            
            precision_weighted = np.sum([w * p for w, p in zip(weights, precisions)])
            recall_weighted = np.sum([w * r for w, r in zip(weights, recalls)])
            f1_weighted = np.sum([w * f for w, f in zip(weights, f1_scores)])
            
            return precision_weighted, recall_weighted, f1_weighted
        elif average == 'binary':
            # For binary classification, return metrics for positive class
            if len(labels) != 2:
                raise ValueError("Binary averaging requires exactly 2 classes")
            return precisions[1], recalls[1], f1_scores[1]
        else:
            raise ValueError(f"Unknown average type: {average}")
    
    @staticmethod
    def roc_auc_score(y_true: np.ndarray, y_scores: np.ndarray) -> float:
        """
        Calculate ROC AUC score for binary classification.
        
        Args:
            y_true: True binary labels
            y_scores: Target scores (probabilities)
            
        Returns:
            ROC AUC score
        """
        # Sort by scores in descending order
        desc_score_indices = np.argsort(y_scores)[::-1]
        y_scores_sorted = y_scores[desc_score_indices]
        y_true_sorted = y_true[desc_score_indices]
        
        # Calculate TPR and FPR at different thresholds
        tprs = []
        fprs = []
        
        thresholds = np.unique(y_scores_sorted)
        thresholds = np.append(thresholds, thresholds[-1] - 1)  # Add point for (0,0)
        
        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            
            tp = np.sum((y_pred == 1) & (y_true == 1))
            fp = np.sum((y_pred == 1) & (y_true == 0))
            tn = np.sum((y_pred == 0) & (y_true == 0))
            fn = np.sum((y_pred == 0) & (y_true == 1))
            
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            tprs.append(tpr)
            fprs.append(fpr)
        
        # Calculate AUC using trapezoidal rule
        fprs = np.array(fprs)
        tprs = np.array(tprs)
        
        # Sort by FPR
        sorted_indices = np.argsort(fprs)
        fprs_sorted = fprs[sorted_indices]
        tprs_sorted = tprs[sorted_indices]
        
        auc = np.trapz(tprs_sorted, fprs_sorted)
        return auc
    
    @staticmethod
    def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                            y_scores: Optional[np.ndarray] = None) -> Dict[str, Union[float, np.ndarray]]:
        """
        Calculate all classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_scores: Prediction scores/probabilities (optional)
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {
            'accuracy': ClassificationMetrics.accuracy_score(y_true, y_pred),
            'confusion_matrix': ClassificationMetrics.confusion_matrix(y_true, y_pred)
        }
        
        # Precision, Recall, F1-score with different averaging
        for avg in ['macro', 'micro', 'weighted']:
            try:
                precision, recall, f1 = ClassificationMetrics.precision_recall_fscore(y_true, y_pred, average=avg)
                metrics[f'precision_{avg}'] = precision
                metrics[f'recall_{avg}'] = recall
                metrics[f'f1_{avg}'] = f1
            except Exception as e:
                warnings.warn(f"Could not calculate {avg} metrics: {e}")
        
        # ROC AUC for binary classification
        if y_scores is not None and len(np.unique(y_true)) == 2:
            try:
                metrics['roc_auc'] = ClassificationMetrics.roc_auc_score(y_true, y_scores)
            except Exception as e:
                warnings.warn(f"Could not calculate ROC AUC: {e}")
        
        return metrics


class StatisticalTests:
    """
    Statistical significance tests for model comparison.
    """
    
    @staticmethod
    def paired_t_test(scores1: np.ndarray, scores2: np.ndarray, 
                     alpha: float = 0.05) -> Tuple[float, float, bool]:
        """
        Perform paired t-test to compare two models.
        
        Args:
            scores1: Performance scores from model 1
            scores2: Performance scores from model 2
            alpha: Significance level
            
        Returns:
            Tuple of (t_statistic, p_value, is_significant)
        """
        if len(scores1) != len(scores2):
            raise ValueError("Score arrays must have the same length")
        
        differences = scores1 - scores2
        t_stat, p_value = stats.ttest_1samp(differences, 0)
        
        is_significant = p_value < alpha
        
        return t_stat, p_value, is_significant
    
    @staticmethod
    def mcnemar_test(y_true: np.ndarray, y_pred1: np.ndarray, y_pred2: np.ndarray,
                    alpha: float = 0.05) -> Tuple[float, float, bool]:
        """
        Perform McNemar's test for comparing two classifiers.
        
        Args:
            y_true: True labels
            y_pred1: Predictions from classifier 1
            y_pred2: Predictions from classifier 2
            alpha: Significance level
            
        Returns:
            Tuple of (chi2_statistic, p_value, is_significant)
        """
        # Create contingency table
        correct1 = (y_pred1 == y_true)
        correct2 = (y_pred2 == y_true)
        
        # McNemar table
        # |        | Model2 Correct | Model2 Wrong |
        # |Model1 Correct |      a      |      b      |
        # |Model1 Wrong   |      c      |      d      |
        
        a = np.sum(correct1 & correct2)      # Both correct
        b = np.sum(correct1 & ~correct2)     # Model1 correct, Model2 wrong
        c = np.sum(~correct1 & correct2)     # Model1 wrong, Model2 correct
        d = np.sum(~correct1 & ~correct2)    # Both wrong
        
        # McNemar's test statistic
        if b + c == 0:
            return 0.0, 1.0, False
        
        chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)  # With continuity correction
        p_value = 1 - stats.chi2.cdf(chi2_stat, df=1)
        
        is_significant = p_value < alpha
        
        return chi2_stat, p_value, is_significant
    
    @staticmethod
    def bootstrap_confidence_interval(scores: np.ndarray, 
                                    confidence: float = 0.95,
                                    n_bootstrap: int = 1000) -> Tuple[float, float]:
        """
        Calculate bootstrap confidence interval for performance metric.
        
        Args:
            scores: Performance scores
            confidence: Confidence level
            n_bootstrap: Number of bootstrap samples
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        np.random.seed(42)  # For reproducibility
        
        bootstrap_scores = []
        n_samples = len(scores)
        
        for _ in range(n_bootstrap):
            # Bootstrap sample
            bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
            bootstrap_sample = scores[bootstrap_indices]
            bootstrap_scores.append(np.mean(bootstrap_sample))
        
        bootstrap_scores = np.array(bootstrap_scores)
        
        # Calculate confidence interval
        alpha = 1 - confidence
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = np.percentile(bootstrap_scores, lower_percentile)
        upper_bound = np.percentile(bootstrap_scores, upper_percentile)
        
        return lower_bound, upper_bound


class ModelComparison:
    """
    Comprehensive model comparison utilities.
    """
    
    @staticmethod
    def compare_models(models_scores: Dict[str, np.ndarray], 
                      test_type: str = 'paired_t_test',
                      alpha: float = 0.05) -> pd.DataFrame:
        """
        Compare multiple models using statistical tests.
        
        Args:
            models_scores: Dictionary mapping model names to score arrays
            test_type: Type of statistical test ('paired_t_test', 'bootstrap')
            alpha: Significance level
            
        Returns:
            DataFrame with comparison results
        """
        model_names = list(models_scores.keys())
        n_models = len(model_names)
        
        # Initialize results matrix
        results = np.zeros((n_models, n_models), dtype=object)
        
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                if i == j:
                    results[i, j] = "Same Model"
                elif i < j:
                    scores1 = models_scores[model1]
                    scores2 = models_scores[model2]
                    
                    if test_type == 'paired_t_test':
                        t_stat, p_value, is_sig = StatisticalTests.paired_t_test(scores1, scores2, alpha)
                        
                        if is_sig:
                            winner = model1 if np.mean(scores1) > np.mean(scores2) else model2
                            results[i, j] = f"{winner} (p={p_value:.4f})"
                        else:
                            results[i, j] = f"No difference (p={p_value:.4f})"
                    
                    # Mirror the result
                    results[j, i] = results[i, j]
                else:
                    continue  # Already filled by symmetry
        
        # Create DataFrame
        comparison_df = pd.DataFrame(results, index=model_names, columns=model_names)
        
        return comparison_df
    
    @staticmethod
    def model_summary_table(models_scores: Dict[str, np.ndarray]) -> pd.DataFrame:
        """
        Create summary statistics table for model comparison.
        
        Args:
            models_scores: Dictionary mapping model names to score arrays
            
        Returns:
            DataFrame with summary statistics
        """
        summary_data = []
        
        for model_name, scores in models_scores.items():
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            min_score = np.min(scores)
            max_score = np.max(scores)
            
            # Bootstrap confidence interval
            ci_lower, ci_upper = StatisticalTests.bootstrap_confidence_interval(scores)
            
            summary_data.append({
                'Model': model_name,
                'Mean': mean_score,
                'Std': std_score,
                'Min': min_score,
                'Max': max_score,
                'CI_Lower': ci_lower,
                'CI_Upper': ci_upper,
                'CI_Width': ci_upper - ci_lower
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('Mean', ascending=False)
        
        return summary_df


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                  task_type: str = 'auto') -> Dict[str, Union[float, np.ndarray]]:
    """
    Comprehensive model evaluation function.
    
    Args:
        model: Trained model with predict method
        X_test: Test features
        y_test: Test targets
        task_type: 'regression', 'classification', or 'auto'
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Determine task type automatically if needed
    if task_type == 'auto':
        if len(np.unique(y_test)) <= 10 and np.all(y_test == y_test.astype(int)):
            task_type = 'classification'
        else:
            task_type = 'regression'
    
    # Calculate appropriate metrics
    if task_type == 'regression':
        n_features = X_test.shape[1] if hasattr(X_test, 'shape') else None
        metrics = RegressionMetrics.calculate_all_metrics(y_test, y_pred, n_features)
    elif task_type == 'classification':
        # Get prediction probabilities if available
        y_scores = None
        if hasattr(model, 'predict_proba'):
            try:
                y_proba = model.predict_proba(X_test)
                if y_proba.shape[1] == 2:  # Binary classification
                    y_scores = y_proba[:, 1]
            except:
                pass
        
        metrics = ClassificationMetrics.calculate_all_metrics(y_test, y_pred, y_scores)
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    return metrics


if __name__ == "__main__":
    # Demo metrics functionality
    from sklearn.datasets import make_regression, make_classification
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import cross_val_score
    
    print("=== Metrics Demo ===")
    
    # Regression example
    print("\n--- Regression Metrics ---")
    X_reg, y_reg = make_regression(n_samples=100, n_features=2, noise=0.1, random_state=42)
    model_reg = LinearRegression()
    model_reg.fit(X_reg, y_reg)
    y_pred_reg = model_reg.predict(X_reg)
    
    reg_metrics = RegressionMetrics.calculate_all_metrics(y_reg, y_pred_reg, n_features=2)
    for metric, value in reg_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Classification example
    print("\n--- Classification Metrics ---")
    X_clf, y_clf = make_classification(n_samples=200, n_features=2, n_redundant=0, 
                                      n_informative=2, n_clusters_per_class=1, random_state=42)
    model_clf = LogisticRegression(random_state=42)
    model_clf.fit(X_clf, y_clf)
    y_pred_clf = model_clf.predict(X_clf)
    y_proba_clf = model_clf.predict_proba(X_clf)[:, 1]
    
    clf_metrics = ClassificationMetrics.calculate_all_metrics(y_clf, y_pred_clf, y_proba_clf)
    for metric, value in clf_metrics.items():
        if isinstance(value, np.ndarray):
            print(f"{metric}:\n{value}")
        else:
            print(f"{metric}: {value:.4f}")
    
    print("\nMetrics demo completed!")