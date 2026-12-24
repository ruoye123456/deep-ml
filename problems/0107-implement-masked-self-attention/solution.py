import numpy as np

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def masked_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Compute masked self-attention.
    """
    W = Q @ K.T / np.sqrt(K.shape[-1]) + mask
    W_s = W - W.max(axis=1,keepdims=True)
    W = np.exp(W_s)/np.exp(W_s).sum(axis=1,keepdims=True)
    res = W @ V
    return res