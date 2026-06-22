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

def f_score(y_true, y_pred, beta):
    """
    Calculate F-Score for a binary classification task.

    :param y_true: Numpy array of true labels
    :param y_pred: Numpy array of predicted labels
    :param beta: The weight of precision in the harmonic mean
    :return: F-Score rounded to three decimal places
    """
    precision_this=precision(y_true,y_pred)
    recall_this=recall(y_true,y_pred)
    f_beta=(1+math.pow(beta,2))*((precision_this*recall_this)/((math.pow(beta,2)*precision_this+recall_this)))
    return np.round(f_beta,3)
