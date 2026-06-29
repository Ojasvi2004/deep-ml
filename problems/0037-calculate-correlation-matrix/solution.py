import numpy as np

def calculate_pearson_coefficient(X,Y):
    numerator=np.sum((X-np.mean(X))*(Y-np.mean(Y)))
    denominator=np.sqrt(np.sum((X-np.mean(X))**2)*np.sum((Y-np.mean(Y))**2))
    return numerator/denominator
def calculate_correlation_matrix(X, Y=None):
    X=np.array(X)
    if Y is None:
        segresgated_features=[]
        for i in range(len(X[0])):
            temp_feature=[]
            for j in range(len(X)):
                temp_feature.append(X[j][i])
            segresgated_features.append(temp_feature)
        #print(segresgated_features)
                
        ans=[]
        for i in range(len(segresgated_features)):
            temp=[]
            for j in range(len(segresgated_features)):
                temp.append(calculate_pearson_coefficient(segresgated_features[i],segresgated_features[j]))
            ans.append(temp)
        return ans
                
    else:
        Y=np.array(Y)
        x_features=[]
        for i in range(len(X[0])):
            x_features.append(X[:,i])
        y_features=[]
        for i in range(len(Y[0])):
            y_features.append(Y[:,i])
        ans=[]
        for i in range(len(x_features)):
            temp=[]
            for j in range(len(y_features)):
                temp.append(calculate_pearson_coefficient(x_features[i],y_features[j]))
            ans.append(temp)
        return ans