import numpy as np
import math

def sigmoid(x):
    return 1/(1+np.exp(-x))

from typing import Tuple
def train_neuron(features: np.ndarray, labels: np.ndarray,
                 initial_weights: np.ndarray, initial_bias: float,
                 learning_rate: float, epochs: int) -> Tuple[np.ndarray, float, list[float]]:
    # Your code here
    W=initial_weights
    b=initial_bias
    X=features
    Y=labels
    m=len(labels)
    mse_list=[]
    # print(X.shape)
    # print(W.shape)
    # print(Y.shape)
    sigmoid_vector=np.vectorize(sigmoid)
    
    for i in range(epochs):
        Z=X@W+b
        Y_hat=sigmoid_vector(Z)
        mse=(1/(m))*np.sum((Y_hat-Y)**2)
        mse_list.append(np.round(mse,4))
        delta=2*(Y_hat-Y)*(Y_hat)*(1-Y_hat)
        # delta=Y_hat-Y
        gradient_weight=(1/(m))*np.matmul(X.T,delta)
        gradient_bias=(1/(m))*np.sum(delta)
        W=W-learning_rate*(gradient_weight)
        b=b-learning_rate*(gradient_bias)

    
    return (np.round(W,4), np.round(b,4), mse_list)