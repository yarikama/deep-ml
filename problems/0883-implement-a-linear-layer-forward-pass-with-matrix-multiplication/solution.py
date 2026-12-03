import torch

def linear_forward(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # TODO: implement y = x W^T + b using PyTorch ops
    # [1, 2] x [2, 3] + [3,]  (align from right)
    return x @ W.T + b
