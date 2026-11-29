import numpy as np

def numerical_gradient_check(
    f, x, analytical_grad, epsilon=1e-7
):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    x = np.array(x, dtype=np.float64, copy=True)
    analytical_grad = np.asarray(analytical_grad, dtype=np.float64)
    numerical_grad = np.zeros_like(x)

    for idx in np.ndindex(x.shape):
        orig_val = x[idx]

        # f(x + epi * e_i)
        x[idx] = orig_val + epsilon
        fx_plus = f(x)

        # f(x - epi * e_i)
        x[idx] = orig_val - epsilon
        fx_minus = f(x)

        # reset
        x[idx] = orig_val

        numerical_grad[idx] = (fx_plus - fx_minus) / (2.0 * epsilon)

    numerator = np.linalg.norm(numerical_grad - analytical_grad)
    denominator = np.linalg.norm(numerical_grad) + np.linalg.norm(analytical_grad)

    if denominator == 0.0:
        relative_error = 0.0

    else:
        relative_error = float(numerator / denominator)

    return numerical_grad, relative_error

