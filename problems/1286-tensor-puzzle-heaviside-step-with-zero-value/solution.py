import numpy as np

def heaviside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise heaviside with zero-value b."""
    # Your code here
    return (a > 0).astype(float) + (a == 0) * b