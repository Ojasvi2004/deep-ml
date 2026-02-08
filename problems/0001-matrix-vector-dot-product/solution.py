# Cell 1
def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) :
    if len(a[0])!=len(b):
        return -1
    ans=[]
    for i in range(len(a)):
        sum=0
        for j in range(len(b)):
            sum=sum+a[i][j]*b[j]
        ans.append(sum)
    return ans