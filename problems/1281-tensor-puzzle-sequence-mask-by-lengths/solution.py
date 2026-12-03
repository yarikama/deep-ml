import numpy as np

def sequence_mask(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Zero out positions j >= lengths[i] in each row i."""
    # Your code here

    valids = np.arange(values.shape[-1]) # (4,)
    mask = valids < lengths[:, None] # (4,) < (2, 1)

    return mask * values # (2, 4) (2, 4)


