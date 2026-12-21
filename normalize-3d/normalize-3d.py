import numpy as np

def normalize_3d(v: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as v.
    """
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    
    if np.any(norm == 0):
        return np.divide(v, norm, out=np.zeros_like(v), where=(norm != 0))
        
    return v / norm
