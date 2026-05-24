import numpy as np
def transform_basis(B: list[list[int]], C: list[list[int]]) -> list[list[float]]:
    b=np.array(B)
    c=np.array(C)
    P=np.matmul(np.linalg.inv(c),b)
    return P