import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    u,v = np.array(U),np.array(V)
    e = r - (u @ v)

    u_new = u + lr *((e*v) - (reg * u))
    v_new = v + lr *((e*u) - (reg * v))
    return u_new , v_new               