import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y = np.array(y)
    values, counts = np.unique(y, return_counts=True)
    # values - class
    # counts - occurane of each class 
    prob = counts / y.shape[0] # the prob of each class 
    h = 0
    for i in range(prob.shape[0]):
        h += (prob[i] * np.log2(prob[i]))
    return np.negative(h)
    