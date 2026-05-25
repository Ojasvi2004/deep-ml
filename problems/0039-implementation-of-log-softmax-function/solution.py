import numpy as np
import math

def log_softmax(scores: list) -> np.ndarray:
    scores=np.array(scores)
    largest=max(scores)
    ans=[]
    summation=0
    for i in range(len(scores)):
        summation=summation+math.exp(scores[i]-largest)
    for i in range(len(scores)):
        
        log_softmax=scores[i]-largest-math.log(summation)
        ans.append(log_softmax)
        
    return np.array(ans)