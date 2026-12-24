import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    """
    Compute scaled dot-product attention weights.

    Args:
        Q: (n_q, d_k) query matrix
        K: (n_k, d_k) key matrix

    Returns:
        Attention weights of shape (n_q, n_k) as a nested list,
        each entry rounded to 4 decimal places.
    """
    W = Q @ K.T
    W = W / np.sqrt(K.shape[-1])
    W_s = W - np.max(W,axis=1,keepdims=True)
    probs = np.exp(W_s)/np.exp(W_s).sum(axis=1, keepdims=True)
    ## numpy本身就可以整体四舍五入
    return probs.round(4).tolist()

