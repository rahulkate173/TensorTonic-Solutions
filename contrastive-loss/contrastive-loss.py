import numpy as np

def contrastive_loss(a: list, b: list, y: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    a,b,y = np.array(a),np.array(b),np.array(y,dtype=int)
    d = np.linalg.norm(a-b,axis=-1) # for [sample,feature] => we get two norm valu and to tacle at end we take mean (as reduction)
    margin = np.float64(margin)
    loss = y * np.square(d) + (1-y)*np.square(np.maximum(0,margin-d))
    if reduction == 'mean':
        return np.mean(loss)
    elif reduction == 'sum':
        return np.sum(loss)
    elif reduction == 'none':
        return loss
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")