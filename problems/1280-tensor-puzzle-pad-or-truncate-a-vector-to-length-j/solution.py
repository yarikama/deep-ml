import numpy as np

def pad_to(a: np.ndarray, j: int) -> np.ndarray:
    """Pad a with zeros (or truncate) to length j."""
    # Your code here
    mask = np.arange(j)[:,None] == np.arange(len(a))
    return mask @ a
