
import numpy as np

def rmse(y_true, y_pred):
    # Write your code here
    print(y_pred.shape)
    rmse_res=np.sqrt(np.mean((y_true-y_pred)**2))
    return round(rmse_res,3)
