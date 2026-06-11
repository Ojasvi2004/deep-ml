import numpy as np
import math

def softmax_apply(z,denom):
    return math.exp(z)/denom   

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    losses=[]
    classes=len(np.unique(y))
    weights=np.zeros((X.shape[1],classes))
    bias=np.zeros(classes)
    one_hot=np.eye(classes)[y]
    for it in range(iterations):
        z=(X@weights)+bias
        for i in range(len(z)):
            denom=0
            for j in range(len(z[i])):
                denom=denom+math.exp(z[i][j])
            for j in range(len(z[i])):
                z[i][j]=softmax_apply(z[i][j],denom=denom)
        y_hat=z
        residuals=y_hat-one_hot
        weights_gradient=X.T@residuals
        bias_gradient=np.sum(residuals,axis=0)
        weights=weights-(learning_rate*weights_gradient)
        bias=bias-(learning_rate*bias_gradient)
        loss=-np.sum(one_hot*np.log(y_hat))
        losses.append(loss)
    coeffs=np.hstack((bias.reshape(-1,1),weights.T))

    return coeffs,losses