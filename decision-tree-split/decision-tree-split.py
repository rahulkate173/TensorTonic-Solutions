import numpy as np


def decision_tree_split(X: list, y: list) -> list:
    """
    Returns the best feature index and threshold.
    """
    x, y = np.asarray(X), np.asarray(y)
    cols = x.T

    output = np.full(cols.shape[0], -1.0)  # Track best Gini gain per feature
    test = np.zeros(cols.shape[0])         # Track best midpoint per feature

    # 1. Fixed: return_counts=True and squared probabilities (probs ** 2)
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    original_gini = 1.0 - np.sum(probs ** 2)

    for idx, col in enumerate(cols):
        uniq = np.unique(col)
        midpoints = (uniq[:-1] + uniq[1:]) / 2.0

        if len(midpoints) == 0:
            output[idx] = -1.0
            continue

        mid_gini = []
        for mid in midpoints:
            mask = col <= mid
            y_l, y_r = y[mask], y[~mask]

            # Left Gini
            _, counts_l = np.unique(y_l, return_counts=True)
            probs_l = counts_l / len(y_l)
            gini_l = 1.0 - np.sum(probs_l ** 2)

            # Right Gini
            _, counts_r = np.unique(y_r, return_counts=True)
            probs_r = counts_r / len(y_r)
            gini_r = 1.0 - np.sum(probs_r ** 2)

            # Weighted Gini & Gain
            w_gini = (len(y_l) / len(y)) * gini_l + (len(y_r) / len(y)) * gini_r
            gain = original_gini - w_gini
            mid_gini.append(gain)

        # 2. Fixed: argmax on mid_gini (the list), not output[idx] (a float)
        ix = np.argmax(mid_gini)
        output[idx] = mid_gini[ix]
        test[idx] = midpoints[ix]

    # 3. Fixed: pick winning feature from output and look up its midpoint in test
    best_feature = int(np.argmax(output))
    best_threshold = float(test[best_feature])

    return [best_feature, best_threshold]