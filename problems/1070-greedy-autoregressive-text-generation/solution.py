import numpy as np

def generate_greedy(model, idx: list, max_new_tokens: int, context_size: int) -> list:
    # Your code here
    for _ in range(max_new_tokens):
        context = idx[-context_size:]
        ## 这里应该接收的是一个（1，T）的numpy
        logits = model(np.array([context]))
        pred = logits[0, -1, :]
        res = np.argmax(pred)
        idx.append(res)
    return idx
