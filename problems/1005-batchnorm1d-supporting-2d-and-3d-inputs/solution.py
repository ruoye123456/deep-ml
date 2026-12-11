import numpy as np

def batchnorm1d(x, gamma, beta, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    """
    BatchNorm1d supporting 2D (N, C) and 3D (N, L, C) inputs.

    Returns a dict with keys 'out', 'running_mean', 'running_var'.
    """
    _axis = (0, ) if len(x.shape) == 2 else (0, 1)
    if training:
        ## numpy里维持维度叫keepdims是复数
        mu = x.mean(axis=_axis, keepdims=True)
        ## numpy里的.var默认是有偏估计
        var = x.var(axis=_axis, keepdims=True)
        x_hat = (x - mu) / np.sqrt(var + eps)
        out = gamma * x_hat + beta
        ## 由于mean和var保留了dim所以running_mean和running_var并不是一维的
        running_mean = ((1 - momentum) * running_mean + momentum * mu).squeeze()
        running_var = ((1 - momentum) * running_var + momentum * var).squeeze()
    else:
        x_hat = (x - running_mean) / np.sqrt(running_var + eps)
        out = gamma * x_hat + beta
    return {"out":out.tolist(), "running_mean":running_mean.tolist(), "running_var":running_var.tolist()}
