def average_pooling_2d(X: list, pool_size: int) -> list:
    """Returns non-overlapping average-pooled windows."""
    h, w = len(X), len(X[0])
    h_out = h // pool_size
    w_out = w // pool_size
    
    out = []  # Store all rows here
    for i in range(h_out):
        row = []
        for j in range(w_out):
            total = 0
            for pi in range(pool_size):
                for pj in range(pool_size):
                    total += X[i * pool_size + pi][j * pool_size + pj]
            row.append(total / (pool_size ** 2))
        out.append(row)  # Append completed row to the 2D output
        
    return out