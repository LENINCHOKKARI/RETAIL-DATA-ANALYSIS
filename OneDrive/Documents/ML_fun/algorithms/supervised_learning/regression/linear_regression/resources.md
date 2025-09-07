# Linear Regression Learning Resources

## Essential Papers

### Foundational Papers
- **Legendre, A. M. (1805)** - "Nouvelles méthodes pour la détermination des orbites des comètes"
  - First introduction of the method of least squares
  - Historical foundation of linear regression

- **Gauss, C. F. (1809)** - "Theoria motus corporum coelestium"
  - Mathematical formalization of least squares method
  - Established theoretical foundations

### Modern Developments
- **Hoerl, A. E., & Kennard, R. W. (1970)** - "Ridge regression: Biased estimation for nonorthogonal problems"
  - Introduction of Ridge regression (L2 regularization)
  - Technometrics, 12(1), 55-67

- **Tibshirani, R. (1996)** - "Regression shrinkage and selection via the lasso"
  - Introduction of Lasso regression (L1 regularization)
  - Journal of the Royal Statistical Society, 58(1), 267-288

## Video Tutorials

### Beginner Level
- **3Blue1Brown - Linear Algebra Series**
  - [Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
  - Excellent visual intuition for matrix operations and linear transformations

- **Khan Academy - Statistics and Probability**
  - [Introduction to Regression](https://www.khanacademy.org/math/statistics-probability/describing-relationships-quantitative-data)
  - Step-by-step explanation of regression concepts

### Intermediate Level
- **StatQuest with Josh Starmer**
  - [Linear Regression, Clearly Explained!!!](https://www.youtube.com/watch?v=nk2CQITm_eo)
  - [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8)
  - Clear explanations with visual aids

- **Andrew Ng - Machine Learning Course**
  - [Linear Regression with One Variable](https://www.coursera.org/learn/machine-learning)
  - [Linear Regression with Multiple Variables](https://www.coursera.org/learn/machine-learning)
  - Comprehensive coverage with mathematical rigor

### Advanced Level
- **MIT 18.065 - Matrix Methods in Data Analysis**
  - [Linear Regression and Least Squares](https://ocw.mit.edu/courses/mathematics/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/)
  - Deep mathematical treatment by Gilbert Strang

## Interactive Demos

### Web-based Visualizations
- **Seeing Theory - Regression Analysis**
  - [https://seeing-theory.brown.edu/regression-analysis/index.html](https://seeing-theory.brown.edu/regression-analysis/index.html)
  - Interactive visualization of regression concepts

- **Explorable Explanations - Linear Regression**
  - [https://setosa.io/ev/ordinary-least-squares-regression/](https://setosa.io/ev/ordinary-least-squares-regression/)
  - Visual explanation of least squares method

- **TensorFlow Playground**
  - [https://playground.tensorflow.org/](https://playground.tensorflow.org/)
  - Interactive neural network playground (includes linear models)

### Jupyter Notebook Tutorials
- **Scikit-learn Documentation**
  - [Linear Models Tutorial](https://scikit-learn.org/stable/modules/linear_model.html)
  - Comprehensive examples and API documentation

- **Python Data Science Handbook**
  - [Linear Regression Example](https://jakevdp.github.io/PythonDataScienceHandbook/05.06-linear-regression.html)
  - Practical implementation examples

## Books and Textbooks

### Introductory Level
- **"An Introduction to Statistical Learning" by James, Witten, Hastie, and Tibshirani**
  - Chapter 3: Linear Regression
  - Free PDF available online
  - Excellent balance of theory and practice

- **"Python Machine Learning" by Sebastian Raschka**
  - Chapter 10: Predicting Continuous Target Variables with Regression Analysis
  - Practical implementation focus

### Advanced Level
- **"The Elements of Statistical Learning" by Hastie, Tibshirani, and Friedman**
  - Chapter 3: Linear Methods for Regression
  - Comprehensive mathematical treatment

- **"Pattern Recognition and Machine Learning" by Christopher Bishop**
  - Chapter 3: Linear Models for Regression
  - Bayesian perspective on linear regression

## Online Courses

### Free Courses
- **Coursera - Machine Learning by Andrew Ng**
  - Weeks 1-2: Linear Regression
  - Excellent mathematical foundation

- **edX - MIT Introduction to Machine Learning**
  - Linear regression module with rigorous treatment

### Paid Courses
- **Udacity - Machine Learning Engineer Nanodegree**
  - Supervised learning section
  - Project-based learning approach

- **DataCamp - Machine Learning with Python**
  - Interactive coding exercises
  - Hands-on practice with real datasets

## Interview Questions

### Conceptual Questions

**Q1: What are the assumptions of linear regression?**
- **Answer:** 
  1. Linearity: Relationship between X and Y is linear
  2. Independence: Observations are independent
  3. Homoscedasticity: Constant variance of residuals
  4. Normality: Residuals are normally distributed
  5. No multicollinearity: Features are not highly correlated

**Q2: What's the difference between R² and adjusted R²?**
- **Answer:** R² measures the proportion of variance explained by the model. Adjusted R² penalizes for the number of features, preventing overfitting when adding irrelevant features. Adjusted R² = 1 - (1-R²)(n-1)/(n-p-1)

**Q3: When would you use Ridge vs Lasso regression?**
- **Answer:** 
  - Ridge: When you want to keep all features but reduce their impact (L2 penalty)
  - Lasso: When you want feature selection (L1 penalty can drive coefficients to zero)
  - Elastic Net: Combination of both when you want some feature selection with grouped variable selection

### Technical Questions

**Q4: Implement gradient descent for linear regression from scratch.**
```python
def gradient_descent(X, y, learning_rate=0.01, iterations=1000):
    m, n = X.shape
    theta = np.zeros(n)
    
    for i in range(iterations):
        predictions = X @ theta
        errors = predictions - y
        gradients = (1/m) * X.T @ errors
        theta -= learning_rate * gradients
    
    return theta
```

**Q5: How do you detect and handle multicollinearity?**
- **Answer:**
  - Detection: Calculate VIF (Variance Inflation Factor), correlation matrix
  - Handling: Remove correlated features, use PCA, Ridge regression, or collect more data

**Q6: What happens when X^T X is not invertible in normal equation?**
- **Answer:** Matrix is singular (determinant = 0), usually due to:
  - Perfect multicollinearity
  - More features than samples
  - Solution: Use pseudo-inverse, regularization, or feature selection

### Practical Questions

**Q7: How do you choose the learning rate for gradient descent?**
- **Answer:**
  - Start with 0.01, monitor cost function
  - If cost increases: reduce learning rate
  - If convergence is slow: increase learning rate
  - Use learning rate scheduling or adaptive methods (Adam, RMSprop)

**Q8: How do you evaluate a linear regression model?**
- **Answer:**
  - R² score: Proportion of variance explained
  - MSE/RMSE: Average prediction error
  - MAE: Robust to outliers
  - Residual analysis: Check assumptions
  - Cross-validation: Generalization performance

## Troubleshooting

### Common Errors and Solutions

**Error: "Matrix is singular"**
- **Cause:** Perfect multicollinearity or more features than samples
- **Solution:** 
  - Remove correlated features
  - Use regularization (Ridge/Lasso)
  - Collect more data
  - Use pseudo-inverse instead of inverse

**Error: "Gradient descent not converging"**
- **Cause:** Learning rate too high, features not scaled, or poor initialization
- **Solution:**
  - Reduce learning rate
  - Scale/normalize features
  - Increase iterations
  - Check for numerical overflow

**Error: "Poor model performance"**
- **Cause:** Non-linear relationships, outliers, or insufficient features
- **Solution:**
  - Feature engineering (polynomial features, interactions)
  - Outlier detection and removal
  - Try non-linear models
  - Collect more relevant features

### Performance Optimization Tips

**Memory Optimization:**
- Use batch gradient descent for large datasets
- Implement online/stochastic gradient descent
- Use sparse matrices for high-dimensional data

**Computational Optimization:**
- Use vectorized operations (NumPy)
- Leverage BLAS libraries (Intel MKL)
- Consider GPU acceleration for very large datasets
- Use Cholesky decomposition for positive definite matrices

**Numerical Stability:**
- Scale features to similar ranges
- Use double precision for critical calculations
- Check condition number of X^T X matrix
- Add small regularization term for stability

### Model Interpretation

**Coefficient Interpretation:**
- Each coefficient represents the change in target for unit change in feature
- Sign indicates direction of relationship
- Magnitude indicates strength (after scaling)

**Statistical Significance:**
- Use t-tests for individual coefficients
- F-test for overall model significance
- Confidence intervals for coefficient estimates

**Residual Analysis:**
- Plot residuals vs fitted values (check homoscedasticity)
- Q-Q plot of residuals (check normality)
- Residuals vs features (check linearity)
- Cook's distance (identify influential points)

## Advanced Topics

### Regularization Techniques
- Ridge Regression (L2): Shrinks coefficients
- Lasso Regression (L1): Feature selection
- Elastic Net: Combines L1 and L2
- Bayesian Linear Regression: Probabilistic approach

### Extensions and Variations
- Polynomial Regression: Non-linear relationships
- Logistic Regression: Classification problems
- Generalized Linear Models: Different error distributions
- Robust Regression: Resistant to outliers

### Modern Developments
- Online Learning: Streaming data
- Distributed Computing: Large-scale datasets
- Automatic Feature Selection: LASSO variants
- Bayesian Methods: Uncertainty quantification