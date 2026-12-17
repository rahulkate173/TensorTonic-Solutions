
import numpy as np


def zscore_standardize(
    X: list, axis: int = 0, eps: float = 1e-12
) -> np.ndarray:
  x = np.array(X, dtype=np.float64)
  mean = np.mean(x, axis=axis, keepdims=True)
  std = np.std(x, axis=axis, keepdims=True)
  safe_std = np.where(std > eps, std, 1.0)
  return np.where(std > eps, (x - mean) / safe_std, 0.0)
