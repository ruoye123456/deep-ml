import numpy as np


def attention_head(E, W_q, W_k, W_down, W_up):
    """One masked self-attention head. Returns (pattern, delta) as nested lists rounded to 4 decimals."""
    Q = E @ W_q.T
    K = E @ W_k.T
    d_head = Q.shape[-1]
    S = Q @ K.T / np.sqrt(d_head)
    n = S.shape[0]
    mask = np.triu(np.ones((n,n),dtype=bool),k=1)
    S = np.where(mask, -np.inf, S)
    S = S - S.max(axis=1,keepdims=True)
    S = np.exp(S)
    S = S / S.sum(axis=1, keepdims=True)
    pattern = np.round(S,decimals=4)
    delta = np.round(S @ (E @ W_down.T) @ W_up.T, decimals=4)
    return pattern.tolist(), delta.tolist()


def output_matrix(heads):
    """The heads' value-up matrices stapled side by side: shape (d, n_heads * d_head)."""
    return np.concatenate([h["W_up"] for h in heads], axis=1)

def multi_head_attention(E, heads):
    """E plus the multi-head update, computed with the output matrix. Rounded to 4 decimals."""
    out = E.copy()
    for h in heads:
        ## 多头注意力的E应该是读取的同一个不能这样顺序去加
        _, delta = attention_head(E, **h)
        out = out + delta
    return out.tolist()

def attention_params(d_model, d_head, n_heads, n_layers):
    """{"per_head", "per_block", "total"} attention weights (query, key, value-down, value-up)."""
    per_head = int(4 * d_model * d_head)
    per_block = int(n_heads * per_head)
    total = int(n_layers * per_block)
    return {
        "per_head": per_head,
        "per_block": per_block,
        "total": total,
    }
