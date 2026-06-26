import numpy as np


def mse(y_true:np.array,y_pred:np.array):
    return np.mean((y_true-y_pred)**2)

def calculate_residuals(y_true:np.array,y_pred:np.array):
    return (y_true-y_pred)

def decision_stump_for_one_feature(X,residuals):
    thresholds=[]
    best_mse=10000
    X = np.array(X)
    residuals = np.array(residuals)

    sorted_indices = np.argsort(X)

    X= X[sorted_indices]
    residuals = residuals[sorted_indices]
    for i in range(1,len(X)):
        thresholds.append((X[i-1]+X[i])/2)
        
    best_threshold = None
    best_left_value = None
    best_right_value = None
    for threshold in thresholds:
        left_val=[]
        right_val=[]
        for i in range(len(X)):
            if X[i]<=threshold:
                left_val.append(residuals[i])
            else:
                right_val.append(residuals[i])
        left_mean=np.mean(left_val)
        right_mean=np.mean(right_val)
        stump_predictions=[]
        for i in range(len(X)):
            if X[i] <= threshold:
                stump_predictions.append(left_mean)
            else:
                stump_predictions.append(right_mean)
        error=mse(residuals,stump_predictions)
        if error<best_mse:
            best_mse=error
            best_left_value=left_mean
            best_right_value=right_mean
            best_threshold=threshold
    return best_threshold, best_left_value, best_right_value, best_mse
        
        
def gradient_boosting_step(X, y, current_predictions, learning_rate=0.1):
    """
    Perform one step of gradient boosting regression using a decision stump.
    
    Args:
        X: Feature matrix (list of lists), shape (n_samples, n_features)
        y: Target values (list), shape (n_samples,)
        current_predictions: Current ensemble predictions (list), shape (n_samples,)
        learning_rate: Learning rate for the update (default 0.1)
    
    Returns:
        List of updated predictions rounded to 4 decimal places
    """
    no_of_features=len(X[0])
    best_threshold = None
    best_left_value = None
    best_right_value = None
    best_feature=None
    best_mse=10000
    residuals=calculate_residuals(np.array(y),np.array(current_predictions))
    for feature in range(no_of_features):
        current_feature=[]
        for i in range(len(X)):
            current_feature.append(X[i][feature])
        threshold, left_value, right_value, error=decision_stump_for_one_feature(current_feature,residuals)
        if error<best_mse:
            best_mse=error
            best_feature=feature
            best_left_value=left_value
            best_threshold=threshold
            best_right_value=right_value
            
    updated_predictions=[]
    for i in range(len(X)):
        if X[i][best_feature]<=best_threshold:
            pred=current_predictions[i]+learning_rate*best_left_value
        else:
            pred=current_predictions[i]+learning_rate*best_right_value
        updated_predictions.append(pred)
    return updated_predictions
            