import numpy as np
import math

def sigmoid(x):
    return 1/(1+np.exp(-x))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    losses=[]

    weights=np.zeros(X.shape[1])
    bias=np.zeros(1)
    sigmoid_vec=np.vectorize(sigmoid)
    for i in range(iterations):
        z=(X@weights)+bias
        p=sigmoid_vec(z)
        residuals=p-y
        weights_gradient=X.T@residuals
        bias_gradient=np.sum(residuals)
        weights=weights-(learning_rate*(weights_gradient))
        bias=bias-(learning_rate*(bias_gradient))
        
        loss=np.sum(-y*np.log(p)-(1-y)*np.log(1-p))
        losses.append(loss)
    
    return np.hstack((bias,weights.T)),losses