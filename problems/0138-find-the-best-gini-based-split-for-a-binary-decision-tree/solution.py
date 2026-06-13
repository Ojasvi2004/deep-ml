import numpy as np
from typing import Tuple
import math

def calculate_gini_entropy(X:np.ndarray):
    values,counts=np.unique(X,return_counts=True)
    gini_entropy=1
    for count in counts:
        gini_entropy=gini_entropy-((count/len(X))**2)
    
    return gini_entropy
        
        
                   
def find_best_split_for_one_feature(X: np.ndarray, y: np.ndarray,feature_idx:int) -> Tuple[int, float]:
    best_threshold=None
    best_feature_index=None
    best_information_gain=None
    ans=-10000
    X_sorted=X
    Y_sorted=y
    thresholds=[]
    
    ##Calculating Parent Entory
    parent_entropy=calculate_gini_entropy(Y_sorted)
    
    ##Buliding threshold list
    thresholds = []
    for val in X_sorted:
        if val not in thresholds:
            thresholds.append(val)
    # print(thresholds)  
    # print(X_sorted) 
    ##Segregating the left and right node elements
    for threshold in thresholds:
        y_left=[]
        y_right=[]
        for i in range(0,len(X_sorted)):
            if X_sorted[i]>threshold:
                y_right.append(Y_sorted[i])
            else:
                y_left.append(Y_sorted[i])
        if len(y_left) == 0 or len(y_right) == 0:
            continue
        entropy_left=calculate_gini_entropy(np.array(y_left))
        entropy_right=calculate_gini_entropy(np.array(y_right))
        entropy_split=(((len(y_right)/len(Y_sorted))*entropy_right)+((len(y_left)/len(Y_sorted))*entropy_left))
        information_gain=parent_entropy-entropy_split
        if information_gain>ans:
            best_information_gain=information_gain
            best_feature_index=feature_idx
            best_threshold=threshold   
        ans=max(information_gain,ans)
        
    return best_feature_index,best_threshold,best_information_gain


def find_best_split(X: np.ndarray, y: np.ndarray) -> Tuple[int, float]:
    idx0=None
    idx1=None
    idx2=None
    ans=-10000
    features=len(X[0])
    for ft in range(features):
        feature=[]
        for i in range(len(X)):
            feature.append(X[i][ft])
        best_feature_index,best_threshold,best_information_gain=find_best_split_for_one_feature(np.array(feature),y,ft)
        if best_information_gain is not None and best_information_gain>ans:
            idx0=best_feature_index
            idx1=best_threshold
            idx2=best_information_gain
            ans=best_information_gain
        
    return (idx0,idx1)  