import numpy as np

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def layer_norm(
    x: np.ndarray, 
    gamma: np.ndarray, 
    beta: np.ndarray, 
    eps: float = 1e-5,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta

def transformer_encoder_layer(
    X: np.ndarray, 
    weights: dict, 
    num_heads: int, 
    eps: float = 1e-5
) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    B, T, D = X.shape # Batch_size, Timestamp, Dimension (Feature)
    d_k = D // num_heads

    #B, T, num_heads, d_k -> B, num_heads, T, d_k 
    Q = (X @ weights["W_q"]).reshape(B, T, num_heads, d_k).transpose(0, 2, 1, 3)
    K = (X @ weights["W_k"]).reshape(B, T, num_heads, d_k).transpose(0, 2, 1, 3)
    V = (X @ weights["W_v"]).reshape(B, T, num_heads, d_k).transpose(0, 2, 1, 3)

    # Q x K / sqrt(dk)
    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(d_k)
    attn_weights = softmax(scores, axis=-1)
    attn_out = attn_weights @ V

    # concate num_heads
    attn_concat = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)
    mha_out = attn_concat @ weights['W_o']

    # residual & layer_norm
    x1 = layer_norm(
        X + mha_out, weights['gamma1'], weights['beta1'], eps
    )

    # 2-layer MLP
    ffn_hidden = np.maximum(
        0, x1 @ weights['W1'] + weights['b1'] # first layer Relu & MLP
    )
    ffn_out = ffn_hidden @ weights['W2'] + weights['b2']

    out = layer_norm(
        x1 + ffn_out, weights['gamma2'], weights['beta2'], eps
    )

    return out
