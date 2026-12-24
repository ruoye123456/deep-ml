import numpy as np

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None) -> tuple:
    """
    Compute Scaled Dot-Product Attention.
    
    Args:
        Q: Query matrix of shape (seq_len_q, d_k)
        K: Key matrix of shape (seq_len_k, d_k)
        V: Value matrix of shape (seq_len_k, d_v)
        mask: Optional binary mask of shape (seq_len_q, seq_len_k)
    
    Returns:
        Tuple of (output, attention_weights)

    """
    W = (Q @ K.T) / np.sqrt(K.shape[-1])
    ## 对None的判断应该是使用is not而不是!=
    if mask is not None:
        ## 应该传进去的是一个bool数组
        W[mask==0] = -np.inf
    W_s = W - W.max(axis=1,keepdims=True)
    Atte = np.exp(W_s) / np.exp(W_s).sum(axis=1,keepdims=True)
    out = Atte @ V
    return out, Atte

