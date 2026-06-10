import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-x))

def threshold_binary_classification(x):
    if x>=0.5:
        return 1
    else :
        return 0
def predict_logistic(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    Implements binary classification prediction using Logistic Regression.

    Args:
        X: Input feature matrix (shape: N x D)
        weights: Model weights (shape: D)
        bias: Model bias

    Returns:
        Binary predictions (0 or 1)
    """
    # Your code here
    y_hat=sigmoid(np.matmul(X,weights)+bias)
    threshold_binary_classification_vec=np.vectorize(threshold_binary_classification)
    y_hat=threshold_binary_classification_vec(y_hat)
    
    return y_hat