import numpy as np
def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    data_noramlized=(data-data.min(axis=0))/(data.max(axis=0)-data.min(axis=0))
    data_standard=(data-data.mean(axis=0))/data.std(axis=0)
    
    return np.round(data_standard,4).tolist(),np.round(data_noramlized,4).tolist()