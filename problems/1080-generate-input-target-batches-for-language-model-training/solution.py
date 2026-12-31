import numpy as np

def get_batch(data: np.ndarray, block_size: int, batch_size: int, seed: int) -> np.ndarray:
    # Your code here
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(data)-block_size,size=batch_size)
    offset = np.arange(block_size)
    ## idx[:, None]是对idx的升维，二维数据遍历data，利用广播机制得到[batch_size,block_size]
    x = data[idx[:, None] + offset]
    y = data[idx[:, None] + offset + 1]
    ## np.stack会新增一个维度
    return np.stack([x, y])
    