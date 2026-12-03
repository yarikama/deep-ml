import torch

def linear_backward(grad_output, x, W):
    # TODO: return (grad_input, grad_W, grad_b) for y = x @ W.T + b

    # grad_output = ∂L/∂y
    # grad_intput = ∂L/∂x = ∂L/∂y * ∂y/∂x = ∂L/∂y * W
    # grad_W = ∂L/∂W = ∂L/∂y * ∂y/∂W = grad_output.T * x

    grad_input = grad_output @ W
    grad_W = grad_output.T @ x
    grad_b = grad_output.sum(dim=0)

    return grad_input, grad_W, grad_b
