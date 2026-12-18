# --- cell 1 ---
from collections import Counter

import torch
import torch.nn.functional as F

class MLP:
    def __init__(self, vocab_size, block_size, emb_dim, hidden, seed):
        """Draw C, W1, b1, W2, b2 (in that order) from one seeded generator; all require grad."""
        g = torch.Generator().manual_seed(seed)
        self.block_size = block_size
        self.C = torch.randn((vocab_size,emb_dim),generator=g)
        ## 避免初始化直接进入tanh饱和区
        self.W1 = torch.randn((block_size*emb_dim,hidden),generator=g) * (5 / 3) / (block_size*emb_dim) ** 0.5
        self.b1 = torch.zeros((hidden,))
        ## 让初始化结果更接近均匀分布
        self.W2 = torch.randn((hidden,vocab_size),generator=g)*0.01
        self.b2 = torch.zeros((vocab_size,))
        ## 初始化的时候如果直接做乘法会导致叶子张量变成中间张量
        for p in self.parameters():
            p.requires_grad_(True)
    def parameters(self):
        """[C, W1, b1, W2, b2]"""
        return [self.C, self.W1, self.b1, self.W2, self.b2]

    def __call__(self, X):
        """(n, block_size) ids -> (n, vocab_size) logits."""
        x = torch.as_tensor(X, dtype=torch.long)
        n = x.shape[0]
        ## 应该是先查表后展平
        x = self.C[x]
        x = x.view(n, -1)
        x = torch.tanh(x @ self.W1 + self.b1)
        x = x @ self.W2 + self.b2
        return x

def build_vocab(words):
    """Return (stoi, itos): '.' -> 0, the sorted characters -> 1, 2, ..."""
    chars = sorted({ch for w in words for ch in w})
    stoi, itos = {}, {}
    for i, ch in enumerate(chars):
        stoi[ch] = i + 1
        itos[i + 1] = ch
    stoi['.'] = 0
    itos[0] = '.'
    return stoi, itos

def build_context_dataset(words, stoi, block_size):
    """Return (X, Y): '.'-padded rolling contexts of length block_size and the next-token ids."""
    xs_h, xs_t = [], []
    ys_h, ys_t = [], []
    for w in words:
        t = '.' + w + '.'
        context_h = [0] * block_size
        context_t = [0] * block_size
        tr = t[::-1]
        for ch1, ch2, ct1, ct2 in zip(t, t[1:], tr, tr[1:]):
            context_h.append(stoi[ch1])
            context_h = context_h[1:]
            context_t.append(stoi[ct1])
            context_t = context_t[1:]
            xs_h.append(context_h.copy())
            xs_t.append(context_t.copy())
            ys_h.append(stoi[ch2])
            ys_t.append(stoi[ct2])
    ## python括号外逗号不会自动换行续写
    return (
    torch.as_tensor(xs_h,dtype=torch.long),torch.as_tensor(xs_t,dtype=torch.long),
    torch.as_tensor(ys_h,dtype=torch.long),torch.as_tensor(ys_t,dtype=torch.long),
    )
        
def evaluate_loss(model, X, Y):
    """Mean cross-entropy of model(X) against Y, as a float, without gradients."""
    with torch.no_grad():
        res = F.cross_entropy(model(X), Y).item()
    return float(res)
    
def train(names: list[str]):
    """Return anything; predict() gets it back. This starter counts how common each letter is."""
    block_size = 3
    seed = 0
    
    stoi, itos = build_vocab(names)
    xs_h, xs_t, ys_h, ys_t = build_context_dataset(names, stoi, block_size)
    
    n = xs_h.shape[0]
    model_h = MLP(len(stoi), block_size, 20, 200, seed)
    model_t = MLP(len(stoi), block_size, 20, 200, seed)
    epochs = 40
    batch_size = min(1024, n)
    lr = 0.1
    g = torch.Generator().manual_seed(seed)
    params_h = model_h.parameters()
    params_t = model_t.parameters()
    
    for _ in range(epochs): 
        steps = n // batch_size + 1
        for i in range(steps):
            ix = torch.randint(0, n, (batch_size,), generator=g)

            logits_h = model_h(xs_h[ix])
            logits_t = model_t(xs_t[ix])
            loss_h = F.cross_entropy(logits_h, ys_h[ix])
            loss_t = F.cross_entropy(logits_t, ys_t[ix])

            for p in params_h:
                p.grad = None
            for p in params_t:
                p.grad = None
                
            loss_h.backward()
            loss_t.backward()

            step_lr = lr if _ < epochs * 0.75 else lr / 10
            with torch.no_grad():
                for p in params_h:
                    p -= step_lr * p.grad
                for p in params_t:
                    p -= step_lr * p.grad
                
        # if _ % 10 == 0:
            # Loss_h = evaluate_loss(model_h, xs_h, ys_h)
            # Loss_t = evaluate_loss(model_t, xs_t, ys_t)
            # print(f"Loss_h{Loss_h}, Loss_t{Loss_t}")
    
    return model_h, model_t, stoi

def predict(model, masked: str) -> list[float]:
    """26 non-negative numbers, one per letter a-z, for the '_' in masked."""
    # Ignores the name entirely: about 4.1 bits per letter.
    # 还可能存在测试的字母在训练集中不存在的情况
    model_h, model_t, stoi = model
    block_size = model_h.block_size
    context_h = [0] * block_size
    context_t = [0] * block_size
    for ch in masked:
        if ch == '_':
            context_h = context_h[-block_size:]
            break
        else:
            context_h.append(stoi.get(ch,0))
    rmasked = masked[::-1]
    
    for ch in rmasked:
        if ch == '_':
            context_t = context_t[-block_size:]
            break
        else:
            context_t.append(stoi.get(ch,0))  
            
    with torch.no_grad():
        logits_h = model_h(torch.as_tensor([context_h]))
        logits_t = model_t(torch.as_tensor([context_t]))
    
    p_h = F.softmax(logits_h, dim=1)
    p_t = F.softmax(logits_t, dim=1)
    
    p_avg = torch.concat([p_h, p_t], dim=0)
    p_mean = p_avg.mean(0).tolist()
    res = [0.0] * 26
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for i, ch in enumerate(alphabet):
        token_id = stoi.get(ch, 0)
        if token_id != 0:
            res[i] = p_mean[token_id]

    # 去掉 '.' 后重新归一化，让 26 个字母之和为 1
    total = sum(res)
    if total > 0:
        res = [p / total for p in res]
    return res