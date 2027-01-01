import numpy as np


def _entropy(labels: np.ndarray) -> float:
    """Calculates the Shannon entropy of a 1D array of class labels."""
    if labels.size == 0:
        return 0.0

    _, counts = np.unique(labels, return_counts=True)
    probs = counts / labels.size
    return float(-np.sum(probs * np.log2(probs)))


def information_gain(y: list, split_mask: list) -> float:
    """Returns the information gain as a float."""
    y_arr = np.asarray(y)
    mask = np.asarray(split_mask, dtype=bool)
    n = y_arr.size

    if n == 0:
        return 0.0

    # Split into left (True) and right (False) child nodes
    y_left = y_arr[mask]
    y_right = y_arr[~mask]

    # Calculate parent and weighted child entropies
    parent_entropy = _entropy(y_arr)
    weighted_child_entropy = (
        (y_left.size / n) * _entropy(y_left)
        + (y_right.size / n) * _entropy(y_right)
    )

    return float(parent_entropy - weighted_child_entropy)
