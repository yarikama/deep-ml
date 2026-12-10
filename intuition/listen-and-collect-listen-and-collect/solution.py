import numpy as np

def attend(query, keys, values):
    # query: what "it" is looking for
    # keys: one row per word, what each word is
    # values: one row per word, what each word says
    # return one row: what "it" collects
    q, k, v = np.asarray(query, dtype=float), np.asarray(keys, dtype=float), np.asarray(values, dtype=float)
    scores = k @ q / np.sqrt(len(q))
    exp_scores = np.exp(scores - np.max(scores))
    weights = exp_scores / np.sum(exp_scores)

    return weights @ v


