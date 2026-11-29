import numpy as np

def pairwise_cosine_similarity(X):
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    unit_x = np.divide(
        X, norms, out=np.zeros_like(X), where=norms != 0
    )
    return np.round(
        unit_x @ unit_x.T, decimals=4
    ).tolist()
