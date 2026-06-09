import numpy as np

def soft_threshold_condition(x, threshold):
    if abs(x) <= threshold:
        return 0
    elif x > threshold:
        return x - threshold
    else:
        return x + threshold


def soft_threshold(w: np.ndarray, threshold: float) -> np.ndarray:
    """Apply soft-thresholding operator element-wise.

    S(w, λ) = sign(w) * max(|w| - λ, 0)

    Args:
        w: Input array
        threshold: Threshold value λ

    Returns:
        Soft-thresholded array where:
        - Values with |w| > λ are shrunk toward zero by λ
        - Values with |w| ≤ λ become exactly zero
    """
    v_func = np.vectorize(soft_threshold_condition)
    result = v_func(w, threshold)

    return result


def l1_regularization_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4
) -> tuple:
    """
    Implement Lasso Regression using ISTA (Iterative Shrinkage-Thresholding Algorithm).

    ISTA alternates between:
        1. Gradient step on MSE loss: w_temp = w - lr * gradient_mse
        2. Proximal step (soft-thresholding): w_new = soft_threshold(w_temp, lr * alpha)

    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples,)
        alpha: L1 regularization strength
        learning_rate: Step size for gradient descent
        max_iter: Maximum iterations
        tol: Convergence tolerance on weight change

    Returns:
        tuple: (weights, bias)

    Note: The bias term is NOT regularized.
    """
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0

    for i in range(max_iter):
        y_hat = np.matmul(X, weights) + bias
        residuals = y_hat - y

        gradient_w = (1 / (2*X.shape[0])) * (X.T @ residuals)
        gradient_b = (1 / (2*X.shape[0])) * np.sum(residuals)

        weights_temp = weights - learning_rate * gradient_w
        weights_new = soft_threshold(weights_temp,learning_rate * alpha)

        bias = bias - learning_rate * gradient_b

        if np.linalg.norm(weights_new - weights) < tol:
            weights = weights_new
            break
        weights = weights_new
    return weights,bias
