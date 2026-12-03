import numpy as np
def matrixmul(a:list[list[int|float]],
              b:list[list[int|float]])-> list[list[int|float]]:
    a = np.array(a)
    b = np.array(b)
    return -1 if a.shape[-1]!=b.shape[0] else (a @ b).tolist()