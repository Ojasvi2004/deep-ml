import numpy as np
import math

def confusion_matrix2(true,predicted):
    # Implement the function here
    ans=[[0,0],[0,0]]
    for i in range(len(true)):
        if true[i]==1 and predicted[i]==1:
            ans[0][0]=ans[0][0]+1
        if true[i]==1 and predicted[i]==0:
            ans[0][1]=ans[0][1]+1
        if true[i]==0 and predicted[i]==1:
            ans[1][0]=ans[1][0]+1
        if true[i]==0 and predicted[i]==0:
            ans[1][1]=ans[1][1]+1
    tp=ans[0][0]
    fp=ans[1][0]  
    fn=ans[0][1]
    tn=ans[1][1]         
    
    return ans,tp,fp,fn,tn
def recall(y_true,y_pred):
    
    confusion,tp,fp,fn,tn=confusion_matrix2(y_true,y_pred)  
    if tp==0 and fn==0:
        return 0.0
    else:
        return tp/(tp+fn)  

def precision(y_true, y_pred):
    confusion,tp,fp,fn,tn=confusion_matrix2(y_true,y_pred)
    if tp==0 and fp==0:
        return 0.0
    return tp/(tp+fp)


def calculate_f1_score(y_true, y_pred):
    """
    Calculate the F1 score based on true and predicted labels.

    Args:
        y_true (list): True labels (ground truth).
        y_pred (list): Predicted labels.

    Returns:
        float: The F1 score rounded to three decimal places.
    """
    # Your code here
    beta=1
    precision_this=precision(y_true,y_pred)
    recall_this=recall(y_true,y_pred)
    denom=((math.pow(beta,2)*precision_this+recall_this))
    if denom==0:
        return 0.0
    f1=(1+math.pow(beta,2))*((precision_this*recall_this)/denom)
    pass
    return round(f1,3)