import numpy as np

def sgd_update(X: np.ndarray, y: np.ndarray, weights: np.ndarray, learning_rate: float, n_iter: int) -> list:
    """
    Perform n_iter steps of stochastic gradient descent on a linear regression
    model with MSE loss, cycling through samples in order.

    Returns the final weight vector as a Python list.
    """
       
    for i in range(n_iter):
        idx=i%len(X)
        mse=((X[idx]@weights)-y[idx])**2
        gradient=2*((X[idx]@weights)-y[idx])*X[idx]
        weights=weights-learning_rate*gradient
        
    return weights  
