import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    # Write code here
    x,y = np.array(x),np.array(y)
    val = np.linalg.norm(x-y)
    return float(val)