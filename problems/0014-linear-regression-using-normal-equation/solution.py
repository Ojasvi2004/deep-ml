import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    X=np.array(X)
    Y=np.array(y).reshape(-1,1)
    beta = (np.linalg.inv(X.T@X))@(X.T)@Y
    beta=np.round(beta.flatten(),4)
    return beta.tolist()