
import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List of class labels
    :return: Gini Impurity rounded to three decimal places
    """
    ans=1
    y=np.array(y)
    values,count=np.unique(y,return_counts=True)
    for i in range(len(count)):
        p=count[i]/len(y)
        ans=ans-(p*p)
        
    return round(ans,3)