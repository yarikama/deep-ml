import numpy as np

def cumsum(a: np.ndarray) -> np.ndarray:
    """Inclusive cumulative sum of 1-D array a without np.cumsum."""
    # Your code here
    idx = np.arange(len(a))
    lower = (idx[:,None] >= idx[None,:]).astype(np.float64)
    return lower @ a