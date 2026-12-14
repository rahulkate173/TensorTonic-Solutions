import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    p_arr = np.asarray(p, dtype=np.float64)
    return p_arr / (p_arr + (1.0 - p_arr) / negative_keep_rate)