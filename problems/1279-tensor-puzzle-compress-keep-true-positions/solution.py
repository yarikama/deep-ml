import numpy as np

def compress(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pack v[g] into the front of a zero vector of length len(v)."""
    g = np.asarray(g, dtype=bool)
    v = np.asarray(v, dtype=float)

    dest = np.cumsum(g) - 1
    rows = np.arange(len(v))[:,None]

    mask = (dest == rows) & g

    return mask @ v

