def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    sum = 0
    for i, j in zip(a, b):
        sum += (i - j) ** 2
    return sum ** 0.5
