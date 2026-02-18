from typing import List
import numpy as np


def find_cov( a:List[float],b:List[float])->float:
    sum=0
    x_mean=np.mean(a)
    y_mean=np.mean(b)
    for i in range(len(a)):
        sum=sum+(a[i]-x_mean)*(b[i]-y_mean)
    return sum/(len(a)-1)
def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    ans = []
    for i in range(len(vectors)):
        temp = []
        for j in range(len(vectors)):
            myoutput = find_cov(vectors[i], vectors[j])
            temp.append(myoutput)
        ans.append(temp)
    return ans


# print(calculate_covariance_matrix([[1, 2, 3], [4, 5, 6]]))