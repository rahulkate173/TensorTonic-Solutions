import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here
    x,y = np.array(X),np.array(y)
    mat = (x.T) @ x
    mul = (x.T) @ y
    I = np.eye(mat.shape[0],mat.shape[1])
    w = np.linalg.inv((mat + (lam * I))) @ mul
    return w.tolist()