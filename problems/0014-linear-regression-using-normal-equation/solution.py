import numpy as np
def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    # Your code here, make sure to round
    x = np.array(X,dtype=float)
    y = np.array(y,dtype=float)
    W = (x.T @ y) @ np.linalg.inv(x.T @ x)
    return W.tolist()