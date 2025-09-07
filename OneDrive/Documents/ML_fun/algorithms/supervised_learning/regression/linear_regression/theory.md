# Linear Regression

## Mathematical Foundation

Linear regression is a fundamental statistical method for modeling the relationship between a dependent variable and one or more independent variables using a linear equation.

### Core Equations

**Simple Linear Regression:**
```
y = β₀ + β₁x + ε
```

**Multiple Linear Regression:**
```
y = β₀ + β₁x₁ + β₂x₂ + ... + βₚxₚ + ε
```

**Matrix Form:**
```
Y = Xβ + ε
```

Where:
- Y is the n×1 response vector
- X is the n×(p+1) design matrix
- β is the (p+1)×1 parameter vector
- ε is the n×1 error vector

### Normal Equation Solution

The optimal parameters are found by minimizing the sum of squared residuals:

```
β̂ = (XᵀX)⁻¹XᵀY
```

### Gradient Descent Solution

For large datasets, we can use iterative optimization:

**Cost Function:**
```
J(β) = (1/2m) Σᵢ₌₁ᵐ (hβ(xᵢ) - yᵢ)²
```

**Update Rule:**
```
β := β - α ∇J(β)
```

Where α is the learning rate.

## Algorithm Intuition

Linear regression finds the best-fitting straight line (or hyperplane in multiple dimensions) through the data points by minimizing the sum of squared vertical distances from points to the line.

### Geometric Interpretation

- The regression line represents the conditional mean of Y given X
- Residuals are the vertical distances from data points to the line
- The method minimizes the sum of squared residuals (least squares)

## Computational Complexity

- **Normal Equation:** O(p³ + p²n) where p is features, n is samples
- **Gradient Descent:** O(kpn) where k is iterations
- **Memory:** O(pn) for storing the design matrix

## Assumptions and Limitations

### Key Assumptions

1. **Linearity:** The relationship between X and Y is linear
2. **Independence:** Observations are independent
3. **Homoscedasticity:** Constant variance of residuals
4. **Normality:** Residuals are normally distributed
5. **No Multicollinearity:** Features are not highly correlated

### Limitations

- Cannot capture non-linear relationships without feature engineering
- Sensitive to outliers
- Assumes linear relationship exists
- Requires careful feature selection for high-dimensional data

## When to Use

### Best Suited For:

- **Regression problems** with continuous target variables
- **Baseline models** for comparison with complex algorithms
- **Interpretable models** where coefficient interpretation is important
- **Small to medium datasets** where computational efficiency matters
- **Linear relationships** between features and target

### Advantages:

- Simple and fast to compute
- Highly interpretable coefficients
- No hyperparameters to tune
- Provides statistical significance tests
- Works well with small datasets

### Disadvantages:

- Assumes linear relationships
- Sensitive to outliers
- Can overfit with many features
- Requires feature scaling for gradient descent

## Comparison with Similar Algorithms

| Algorithm | Complexity | Interpretability | Flexibility | Overfitting Risk |
|-----------|------------|------------------|-------------|------------------|
| Linear Regression | Low | High | Low | Low |
| Polynomial Regression | Medium | Medium | Medium | Medium |
| Ridge Regression | Low | High | Low | Lower |
| Lasso Regression | Low | High | Medium | Lower |
| Random Forest | High | Low | High | Medium |

## Hyperparameters

### Normal Equation Method:
- **fit_intercept:** Whether to calculate intercept (default: True)
- **normalize:** Whether to normalize features (default: False)

### Gradient Descent Method:
- **learning_rate (α):** Step size for parameter updates
  - Range: 0.001 to 1.0
  - Impact: Too high causes divergence, too low causes slow convergence
- **max_iterations:** Maximum number of training iterations
  - Range: 100 to 10,000
  - Impact: More iterations = better convergence but longer training
- **tolerance:** Convergence threshold for cost function
  - Range: 1e-8 to 1e-3
  - Impact: Smaller values = more precise but slower convergence

### Tuning Strategies:

1. **Learning Rate:** Start with 0.01, adjust based on convergence behavior
2. **Iterations:** Monitor cost function to determine sufficient iterations
3. **Feature Scaling:** Always scale features for gradient descent
4. **Regularization:** Consider Ridge/Lasso for high-dimensional data

## Performance Metrics

- **R² Score:** Coefficient of determination (0 to 1, higher is better)
- **Mean Squared Error (MSE):** Average squared prediction errors
- **Root Mean Squared Error (RMSE):** Square root of MSE
- **Mean Absolute Error (MAE):** Average absolute prediction errors