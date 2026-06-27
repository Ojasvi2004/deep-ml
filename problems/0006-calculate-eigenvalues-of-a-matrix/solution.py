import numpy as np
def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    matrix_arr=np.array(matrix)
    eigenvalues=np.linalg.eigvals(matrix_arr)
    return eigenvalues