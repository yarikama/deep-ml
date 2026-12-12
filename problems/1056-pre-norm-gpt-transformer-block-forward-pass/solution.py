import numpy as np

def layer_norm(x, gamma, beta, eps):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / (np.sqrt(var) + eps) + beta

def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def gelu(z):
    return 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * (z ** 3))))

def pre_norm_transformer_block(x, params, num_heads):
    """
    Pre-norm Transformer block forward pass.

    Args:
        x: numpy array of shape (batch, seq_len, emb_dim)
        params: dict with keys 'ln1_gamma','ln1_beta','ln2_gamma','ln2_beta',
                'W_q','W_k','W_v','W_o','W_ff1','b_ff1','W_ff2','b_ff2'
        num_heads: int, number of attention heads (emb_dim must be divisible by num_heads)

    Returns:
        numpy array of shape (batch, seq_len, emb_dim)
    """
    B, T, D = x.shape
    d_head = D // num_heads

    # do layer norm first
    h = layer_norm(
        x, params['ln1_gamma'], params['ln1_beta'], eps=1e-5
    )

    Q = (h @ params['W_q']).reshape(B, T, num_heads, d_head).transpose(0, 2, 1, 3)
    K = (h @ params['W_k']).reshape(B, T, num_heads, d_head).transpose(0, 2, 1, 3)
    V = (h @ params['W_v']).reshape(B, T, num_heads, d_head).transpose(0, 2, 1, 3)

    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(d_head)

    # Casual mask
    casual_mask = np.ones((T, T), dtype=bool)
    casual_mask = np.triu(casual_mask, k=1) # upple triangular, and move displayment by 1
    scores = np.where(casual_mask, -np.inf, scores)

    attn_weights = softmax(scores, axis=-1)
    attn_out = attn_weights @ V 

    mha_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D) @ params['W_o']
    x = x + mha_out # residual

    h = layer_norm(x, params['ln2_gamma'], params['ln2_beta'], eps=1e-5)
    ffn_hidden = gelu(h @ params['W_ff1'] + params['b_ff1'])
    ffn_out = ffn_hidden @ params['W_ff2'] + params['b_ff2']
    x = x + ffn_out 

    return x
