import numpy as np
def receptive_field(kernel_sizes, dilations):
    """R = 1 + sum((k - 1) * d) over layers. Returns int."""
    # Your code here
    # print(kernel_sizes, dilations)
    k = np.array(kernel_sizes)
    d = np.array(dilations) 
    R = 1 + np.dot(k-1, d)
    return int(R)

def wavenet_receptive_field(n_layers, kernel_size, n_blocks=1):
    """n_blocks blocks of dilations 1, 2, 4, ..., 2**(n_layers-1). Returns int."""
    # Your code here
    R = receptive_field(np.full(n_layers,kernel_size,dtype=np.int64), 2 ** np.arange(n_layers,dtype=np.int64))* n_blocks - n_blocks + 1
    return int(R)

def causal_padding(kernel_size, dilation):
    """Left padding that keeps the sequence length: (kernel_size - 1) * dilation."""
    return int((kernel_size - 1) * dilation)
