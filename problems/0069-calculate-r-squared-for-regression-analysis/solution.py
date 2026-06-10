
import numpy as np

def r_squared(y_true, y_pred):
    mean=np.mean(y_true)
    ssr=0
    ssmean=0
    for i in range (len(y_true)):
        ssr=ssr+(y_true[i]-y_pred[i])**2
        ssmean=ssmean+(y_true[i]-mean)**2
    r2=1-(ssr/ssmean)
    return r2
