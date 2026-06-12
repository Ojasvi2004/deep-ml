import numpy as np

def calculate_variance(X:list):
    X=np.array(X)
    return np.var(X)


def best_variance_reduction_split_for_one_feature(X: np.ndarray, y: np.ndarray,feature_index:int) -> int:
    
    """
    Find the split (feature, threshold) that maximizes variance reduction.
    Return [feature_index, threshold, variance_reduction].
    """
    best_threshold=None
    best_feature=None
    best_variance_reduction=None
    root_variance=calculate_variance(y.tolist())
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
        
    if best_threshold is None:
        return [-1, 0.0, 0.0]
    
    return [idx0,idx1,idx2]