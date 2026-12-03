import numpy as np
def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    M = np.array(matrix)
    eigenvalues, eigenvectors = np.linalg.eig(M)
    return eigenvalues.tolist()