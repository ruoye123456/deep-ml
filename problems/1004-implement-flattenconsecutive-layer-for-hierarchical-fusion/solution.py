import numpy as np

def flatten_consecutive(x: np.ndarray, n: int) -> np.ndarray:
    """
    Group every n consecutive time steps and fuse them into the channel dim.

    Args:
        x: input array of shape (B, T, C), with T divisible by n.
        n: group size.

    Returns:
        Array of shape (B, T//n, C*n), or (B, C*n) if T//n == 1.
    """
    B, T, C = x.shape
    x = x.reshape(B, T // n, C * n)
    return x if T // n != 1 else x.squeeze(axis = 1)
