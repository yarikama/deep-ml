import numpy as np

def flatten(A: np.ndarray) -> np.ndarray:
    """Row-major flatten of 2-D array A without reshape/ravel."""
    # Your code here
    r, c = A.shape
    if r == 0 or c == 0:
        return np.empty(0, dtype=A.dtype)

    idx = np.arange(r * c)
    rows = idx // c
    cols = idx % c
    # print(rows, cols)
    return A[rows, cols]
