import numpy as np


def nearest(W_E, vocab, vec, k=3, exclude=()):
    """The k words whose embeddings (columns of W_E) have the highest cosine similarity with vec."""
    W_E = np.asarray(W_E, dtype=float).T
    vec = np.asarray(vec, dtype=float)
    sim = W_E @ vec
    ## 需要加入axis约束，否则是对整个矩阵求norm
    norm1 = np.linalg.norm(W_E,axis=1)
    norm2 = np.linalg.norm(vec)
    sim = sim / (norm1 * norm2)
    ## 排序并取稳定索引
    order = np.argsort(-sim, kind="stable")
    res = []
    for j in order:
        if vocab[j] in exclude:
            continue
        else:
            res.append((vocab[j], round(sim[j],4)))
    return res[:k]


def analogy(W_E, vocab, a, b, c, k=1):
    """a is to b as c is to ?: the nearest words to E[b] - E[a] + E[c], leaving out a, b and c."""
    wtoi = {w : i for i, w in enumerate(vocab)}
    W_E = np.asarray(W_E, dtype=float)
    E_a, E_b, E_c = W_E[:,wtoi[a]], W_E[:,wtoi[b]], W_E[:,wtoi[c]]
    E_d = (E_c + E_b - E_a)
    res = nearest(W_E, vocab, E_d, k=k, exclude=(a,b,c))
    return res



def direction_scores(W_E, vocab, plus, minus, words):
    """Dot product of each word's embedding with the direction E[plus] - E[minus]."""
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    direction = W_E[:, word_to_idx[plus]] - W_E[:, word_to_idx[minus]]
    return {
        str(w): round(float(np.dot(W_E[:, word_to_idx[w]], direction)), 4)
        for w in words
    }
