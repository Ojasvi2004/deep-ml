import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
    
	l=(1/X.shape[0])*np.matmul(np.transpose(np.matmul(X,w)-y_true),(np.matmul(X,w)-y_true))+alpha*np.matmul(w.transpose(),w)
	return l
