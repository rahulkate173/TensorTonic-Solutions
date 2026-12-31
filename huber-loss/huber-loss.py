import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    y_pred,y_true=np.asarray(y_pred),np.asarray(y_true)
    e = y_true - y_pred
    loss = 0
    check = np.abs(e)
    loss = np.where(check<=delta,0.5 *(e**2),(delta * check) - (0.5 * (delta **2 )))
    return float(loss.mean()) 