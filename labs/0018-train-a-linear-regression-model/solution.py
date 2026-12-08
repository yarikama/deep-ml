# --- cell 1 ---
import numpy as np

def train(X, y, W, b):
    """
    Train linear regression weights on standardized data.
    
    Args:
        X: numpy array of shape (n_samples, n_features) -- standardized features
        y: numpy array of shape (n_samples,) -- standardized targets
        W: numpy array of shape (n_features,) -- initial random weights
        b: float -- initial bias (0.0)
    
    Returns:
        W: numpy array of shape (n_features,) -- trained weights
        b: float -- trained bias
    """
    # TODO: implement your training strategy here
    # You can use ANY approach: gradient descent, normal equation,
    # momentum, adaptive learning rates, mini-batching, etc.
    W = W.copy()
    
    n = X.shape[0]
    lr = 0.1
    
    epochs = 1000
    
    for _ in range(epochs):
        preds = X @ W + b
        error = preds - y
        dW = (2.0 / n) * (X.T @ error)
        db = (2.0 / n) * np.sum(error)
        
        W -= lr * dW
        b -= lr * db
        
    return W, b