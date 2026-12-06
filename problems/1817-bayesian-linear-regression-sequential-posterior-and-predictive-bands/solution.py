import numpy as np

def posterior(X, y, m0, S0, sigma2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    m0 = np.asarray(m0, dtype=float)
    S0 = np.asarray(S0, dtype=float)

    S0_inv = np.linalg.inv(S0)
    SN_inv = S0_inv + (X.T @ X) / sigma2
    SN = np.linalg.inv(SN_inv)
    mN = SN @ (S0_inv @ m0 + (X.T @ y) / sigma2)
    return mN, SN 

def sequential_posterior(X, y, m0, S0, sigma2):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.asarray(m0, dtype=float).copy()
    S = np.asarray(S0, dtype=float).copy()
    
    N, D = X.shape
    means = np.zeros((N, D), dtype=float)

    for i in range(N):
        m, S = posterior(X[i:i+1], y[i:i+1], m, S, sigma2)
        means[i] = m

    return m, S, means

def predictive(X_test, mN, SN, sigma2):
    mean = X_test @ mN
    var = sigma2 + np.sum((X_test @ SN) * X_test, axis=1)
    return mean, var
