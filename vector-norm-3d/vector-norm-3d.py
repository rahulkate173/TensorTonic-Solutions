import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
    """
    Returns a float or a NumPy array.
    """
    # Write code here
    arr = np.array(v)
    if arr.ndim > 1:
        return np.linalg.norm(arr,axis=1)
    return np.linalg.norm(arr)