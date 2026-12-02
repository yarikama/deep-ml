import numpy as np

def triu_ones(n: int) -> np.ndarray:
    """n x n upper-triangular matrix of ones (including diagonal)."""
    # Your code here
    indices = np.arange(n)
    return (indices[:, None] <= indices[None,:]).astype(np.float64)
