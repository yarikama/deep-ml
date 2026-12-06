import numpy as np

def linspace(start, stop, n: int) -> np.ndarray:
    """n evenly spaced values from start to stop inclusive."""
    # Your code here
    if n == 0:
        return np.empty(0, dtype=float)

    if n == 1:
        return np.array([float(start)], dtype=float)

    t = np.arange(n, dtype=float) / (n - 1)

    return start + t * (stop - start)
