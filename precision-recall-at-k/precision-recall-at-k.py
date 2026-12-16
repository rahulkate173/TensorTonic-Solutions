import numpy as np 
def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Write code here
    recommended = np.array(recommended)[:k]
    relevant = np.array(relevant)
    intersect = np.intersect1d(recommended,relevant).shape[0]
    precision = intersect / k
    recall = intersect / relevant.shape[0]
    return [precision,recall]
    