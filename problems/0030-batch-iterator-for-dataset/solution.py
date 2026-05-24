import numpy as np

def batch_iterator(X, y=None, batch_size=64):
    ans=[]
    if y is None:
        for i in range(0,len(X),batch_size):
            ans.append(X[i:i+batch_size])
        return ans
    else:
        for i in range(0,len(X),batch_size):
            temp=[]
            temp.append(X[i:i+batch_size])
            temp.append(y[i:i+batch_size])
            ans.append(temp)
            
        return ans