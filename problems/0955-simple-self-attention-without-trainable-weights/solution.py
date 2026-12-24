import numpy as np

def simple_self_attention(X: list[list[float]]) -> list[list[float]]:
    """
    Compute context vectors using simple self-attention (no trainable weights).

    Args:
        X: Input embeddings of shape (T, d) as a list of lists.

    Returns:
        Context vectors of shape (T, d) as a list of lists.
    """
    x = np.asarray(X,dtype=float)
    W = x @ x.T
    W_s = W - np.max(W,axis=1,keepdims=True)
    prob = np.exp(W_s)/np.sum(np.exp(W_s),axis=1,keepdims=True)
    res = prob @ x 
    return res.tolist()
