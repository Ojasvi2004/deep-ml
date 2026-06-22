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
