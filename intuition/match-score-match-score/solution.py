def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it
    res = 0
    for (i, j) in zip (taste, movie):
        res += i * j 
    return res
