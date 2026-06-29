import numpy as np
import math

def compute_norm(arr: np.ndarray, norm_type: str) -> float:
    """
    Compute the specified norm of the input array.
    
    Args:
        arr: Input numpy array (1D or 2D)
        norm_type: Type of norm ('l1', 'l2', or 'frobenius')
    
    Returns:
        The computed norm as a float
    """
    result=0
    if norm_type=='l1':
        for el in arr:
            result=result+abs(el)
        return result
    elif norm_type=='l2':
        temp=0
        for el in arr:
            temp=temp+math.pow(el,2)
        return math.sqrt(temp)
    else:
        for i in range(len(arr)):
            for j in range(len(arr[0])):
                result=result+math.pow(arr[i][j],2)
        return math.sqrt(result)
