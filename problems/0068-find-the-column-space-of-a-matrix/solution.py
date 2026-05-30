
import numpy as np

def matrix_image(A):
    rank=np.linalg.matrix_rank(A)
    independent_col_indeces=A[:,:rank]
    # print(independent_col_indeces)
    return independent_col_indeces
