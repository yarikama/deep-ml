import numpy as np


def maxout(t_tilde):
    """Return the max of each adjacent pair of t_tilde (length 2l -> l)."""
    t_tilde = np.asarray(t_tilde, dtype=float)
    return t_tilde.reshape(-1, 2).max(axis=1)


def next_word_probs(s_prev, y_prev, c, E, U_o, V_o, C_o, W_o):
    """Return the next-word probability vector of RNNsearch's maxout deep output."""
    s_prev = np.asarray(s_prev, dtype=float)
    c = np.asarray(c, dtype=float)
    E = np.asarray(E, dtype=float)
    U_o = np.asarray(U_o, dtype=float)
    V_o = np.asarray(V_o, dtype=float)
    C_o = np.asarray(C_o, dtype=float)
    W_o = np.asarray(W_o, dtype=float)

    e_prev = E[:, y_prev]
    t_tilde = U_o @ s_prev + V_o @ e_prev + C_o @ c
    t = maxout(t_tilde)
    logits = W_o @ t 

    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits)
