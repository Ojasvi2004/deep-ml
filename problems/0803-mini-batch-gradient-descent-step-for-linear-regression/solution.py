import numpy as np

def mini_batch_gd_step(X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float, batch_indices: list, lr: float) -> np.ndarray:
    """
    Perform one mini-batch gradient descent update step for linear regression with MSE loss.
    Returns a 1D array of length D+1: updated weights followed by updated bias.
    """
    m=len(batch_indices)
    
    X_batch=[]
    Y_batch=[]
    for i in batch_indices:
            X_batch.append(X[i])
            Y_batch.append(y[i])
    X_batch_arr=np.array(X_batch)
    Y_batch_arr=np.array(Y_batch)
    predictions=X_batch_arr@weights+bias
    weight_gradient=(2/m)*X_batch_arr.T@(predictions-Y_batch_arr)
    bias_gradient=(2/m)*np.sum(predictions-Y_batch_arr)
    weights=weights-lr*weight_gradient
    bias=bias-lr*bias_gradient
    return np.concatenate([weights, [bias]])
