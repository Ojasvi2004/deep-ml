import math
import numpy as np
def sigmoid(x):
    return 1/(1+np.exp(-x))

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    x=np.array(features)
    y=np.array(labels)
    w=np.array(weights)
    b=np.array(bias)
    
    probabilities=sigmoid(np.matmul(x,w)+b)
    mse=0
    for i in range(len(labels)):
        mse=mse+(y[i]-probabilities[i])**2
        
    return probabilities, mse/(len(labels))