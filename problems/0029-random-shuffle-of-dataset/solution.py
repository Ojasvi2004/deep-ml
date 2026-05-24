import random
import numpy as np
def shuffle_data(X, y, seed=None):
    if seed is not None:
        np.random.seed(seed)
    indices=np.random.permutation(len(X))
    
    X_shuffeled=X[indices]
    Y_shuffeled=y[indices]
    
    
            
    
    return X_shuffeled,Y_shuffeled