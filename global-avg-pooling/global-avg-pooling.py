import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    x = np.array(x, dtype=float)
    
    if x.ndim == 3:
        C, H, W = x.shape
        out = [x[c].mean() for c in range(C)]
        return np.array(out)
        
    elif x.ndim == 4: # so here are n batched (c,h,w) arra
        N, C, H, W = x.shape
        out = []
        for n in range(N):
            row = [x[n, c].mean() for c in range(C)]
            out.append(row)
        return np.array(out)
