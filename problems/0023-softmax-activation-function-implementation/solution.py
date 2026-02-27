import math
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    denom=0
    ans=[]
    for i in scores:
        denom=denom+(math.e**i)
    for i in scores:
        temp=(math.e**i)/denom
        ans.append(temp)
    return np.round(ans,4)