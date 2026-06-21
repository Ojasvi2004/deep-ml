import numpy as np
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
    
    return ans


def precision(y_true, y_pred):
    confusion=confusion_matrix2(y_true,y_pred)
    tp=confusion[0][0]
    fp=confusion[1][0]
    if tp==0 and fp==0:
        return 0.0
    return tp/(tp+fp)