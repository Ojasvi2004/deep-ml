
from collections import Counter

def confusion_matrix(data):
    # Implement the function here
    ans=[[0,0],[0,0]]
    for point in data:
        if point[0]==1 and point[1]==1:
            ans[0][0]=ans[0][0]+1
        if point[0]==1 and point[1]==0:
            ans[0][1]=ans[0][1]+1
        if point[0]==0 and point[1]==1:
            ans[1][0]=ans[1][0]+1
        if point[0]==0 and point[1]==0:
            ans[1][1]=ans[1][1]+1
    
    return ans