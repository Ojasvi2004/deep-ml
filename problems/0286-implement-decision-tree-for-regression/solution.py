import numpy as np
import math
from typing import Tuple

def calculate_variance(X:list):
    X=np.array(X)
    return np.var(X)


def best_variance_reduction_split_for_one_feature(X: np.ndarray, y: np.ndarray,feature_index:int) -> int:
    
    """
    Find the split (feature, threshold) that maximizes variance reduction.
    Return [feature_index, threshold, variance_reduction].
    """
    X=np.array(X)
    y=np.array(y)
    best_threshold=None
    best_feature=None
    best_variance_reduction=None
    root_variance=calculate_variance(y)
    indeces=np.argsort( X)
    X=X[indeces]
    y=y[indeces]
    
    threshholds=[]
    ans=-1000000
    for i in range(1,len(X)):
        threshholds.append((X[i-1]+X[i])/2)
    for i in range(len(threshholds)):
        left_y=[]
        right_y=[]
        for j in range(len(X)):
            if X[j]<threshholds[i]:
                left_y.append(y[j])
            else:
                right_y.append(y[j])
        if len(left_y)==0 or len(right_y)==0:
            continue
        left_var=calculate_variance(left_y)
        right_var=calculate_variance(right_y)
        var_reduction=root_variance-(((len(left_y)/len(y))*left_var)+((len(right_y)/len(y))*right_var))
        if ans<var_reduction:
            best_variance_reduction=var_reduction
            best_threshold=threshholds[i]
            best_feature=feature_index
        ans=max(ans,var_reduction)
                
    
    return best_feature,best_threshold,best_variance_reduction

def best_variance_reduction_split(X: np.ndarray, y: np.ndarray) -> list:
    """
    Find the split (feature, threshold) that maximizes variance reduction.
    Return [feature_index, threshold, variance_reduction].
    """
    idx0=None
    idx1=None
    idx2=None
    features=len(X[0])
    ans=-10000
    for i in range(features):
        currentfeature=[]
        for j in range(len(X)):
            currentfeature.append(X[j][i])
        best_feature,best_threshold,best_variance_reduction=best_variance_reduction_split_for_one_feature(np.array(currentfeature),y,feature_index=i)
        if best_variance_reduction is not None and best_variance_reduction>ans:
            idx0=best_feature
            idx1=best_threshold
            idx2=best_variance_reduction
            ans=best_variance_reduction
        
    if idx0 is None:    
        return [None, None, None]
    
    return [idx0,idx1,idx2]


def build_tree(X_train, y_train,depth, max_depth=2, min_samples_split=2):
    X_train = np.array(X_train)  
    y_train = np.array(y_train)  
    if(depth>=max_depth) or len(y_train) < min_samples_split:
        return {"value":np.mean(y_train)}
    best_feature,best_threshold,best_variance_reduction=best_variance_reduction_split(X=X_train,y=y_train)
    if best_feature is None:
        return {"value": np.mean(y_train)}
    left_mask=X_train[:,best_feature]<=best_threshold
    right_mask=X_train[:,best_feature]>best_threshold
    X_left=X_train[left_mask]
    X_right=X_train[right_mask]
    y_left = y_train[left_mask]
    y_right = y_train[right_mask]
    if len(y_left) == 0 or len(y_right) == 0:
        return {"value": np.mean(y_train)}
    left_tree=build_tree(
        X_left,
        y_left,
        depth+1,
        max_depth,
        min_samples_split
    )
    right_tree=build_tree(
        X_right,
        y_right,
        depth+1,
        max_depth,
        min_samples_split
    )
    return {
    "feature": best_feature,
    "threshold": best_threshold,
    "left": left_tree,
    "right": right_tree
    }
    
    
def predict_one(x, tree):
    
    # Leaf node
    if "value" in tree:
        return tree["value"]

    feature = tree["feature"]
    threshold = tree["threshold"]

    if x[feature] <= threshold:
        return predict_one(x, tree["left"])
    else:
        return predict_one(x, tree["right"])
    
def predict(X_test, tree):
    predictions = []

    for x in X_test:
        predictions.append(
            predict_one(x, tree)
        )

    return [round(x, 4) for x in predictions]
    



def decision_tree_regressor(X_train, y_train, X_test, max_depth=2, min_samples_split=2):
    """
    Build a decision tree for regression and predict on test data.
    
    Args:
        X_train: Training features, shape (n_samples, n_features)
        y_train: Training targets, shape (n_samples,)
        X_test: Test features, shape (m_samples, n_features)
        max_depth: Maximum depth of the tree
        min_samples_split: Minimum samples required to split a node
    
    Returns:
        List of predictions for X_test, rounded to 4 decimal places
    """
    tree = build_tree(
    X_train,
    y_train,
    depth=0,
    max_depth=max_depth,
    min_samples_split=min_samples_split
        )

    predictions = predict(X_test, tree)
    return    predictions