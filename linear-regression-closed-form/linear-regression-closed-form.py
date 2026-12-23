import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    x,y = np.asarray(X),np.asarray(y)
    n,d = x.shape
    w = np.linalg.inv((x.T @ x)) @ x.T @ y
    return w 