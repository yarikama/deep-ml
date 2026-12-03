import numpy as np

def roll(a: np.ndarray) -> np.ndarray:
    """Circular left shift by one."""
    return a[(np.arange(a.shape[0]) + 1) % a.shape[0]]
