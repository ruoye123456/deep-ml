import numpy as np

class Sequential:
    """Ordered container of layers with a flat parameters() view."""
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for l in self.layers:
            x = l(x)
        return x
    ## 核心要的是p现在返回的是列表的集合
    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]
