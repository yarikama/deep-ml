import numpy as np

def bincount(a: np.ndarray, n_bins: int) -> np.ndarray:
    """Count occurrences of 0..n_bins-1 in integer array a."""
    return (np.arange(n_bins)[:,None] == a).sum(axis=-1)

