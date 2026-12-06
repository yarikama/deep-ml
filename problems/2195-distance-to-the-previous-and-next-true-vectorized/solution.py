import numpy as np

def true_distances(mask):
    """Distance to the previous and next True along the last axis, -1 where none exists."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        empty = np.empty(m.shape, dtype=int).tolist()
        return {
            "prev": empty, "next": empty,
        }

    idx = np.arange(m.shape[-1])

    def _prev_dist(arr):
        last_true = np.maximum.accumulate(np.where(arr, idx, -1), axis=-1)
        return np.where(last_true == -1, -1, idx - last_true)

    return {
        "prev": _prev_dist(m).tolist(),
        "next": _prev_dist(m[...,::-1])[...,::-1].tolist()
    }


