import numpy as np


def cross_attention(decoder_x, encoder_out, W_q, W_k, W_v, src_pad_mask=None):
    """
    Encoder-decoder attention: queries from decoder states, keys and values from encoder output.

    decoder_x:    (tgt_len, d_model)
    encoder_out:  (src_len, d_model)
    W_q, W_k:     (d_model, d_k)
    W_v:          (d_model, d_v)
    src_pad_mask: optional (src_len,) boolean / 0-1 array, True or 1 at padded source positions

    Returns (output, weights) with shapes (tgt_len, d_v) and (tgt_len, src_len).
    Masked source positions must have weight exactly 0.
    """
    decoder_x = np.asarray(decoder_x,dtype=float)
    encoder_out = np.asarray(encoder_out,dtype=float)
    W_q = np.asarray(W_q,dtype=float)
    W_k = np.asarray(W_k,dtype=float)
    W_v = np.asarray(W_v,dtype=float)
    mask = np.asarray(src_pad_mask,dtype=bool)
    Q = decoder_x @ W_q
    K = encoder_out @ W_k
    V = encoder_out @ W_v
    W = Q @ K.T / np.sqrt(K.shape[-1])
    ## np.where(condition, x, y)相当于x if condition else y，会首先自动广播
    W = np.where(mask,-np.inf,W)
    W_s = W - W.max(axis=1,keepdims=True)
    probs = np.exp(W_s)/np.exp(W_s).sum(axis=1,keepdims=True)
    res = probs @ V 
    return res, probs

