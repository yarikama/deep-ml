import numpy as np

def listen(query, keys):
    # query: what "it" is looking for, [animal, place]
    # keys: one row per word, what each word is, [animal, place]
    # return one share per word: how much "it" listens to it
    q = np.asarray(query, dtype=float)
    k = np.asarray(keys, dtype=float)

    scores = k @ q #(3, 2) * (2,)

    # stable softmax
    exp_scores = np.exp(scores - np.max(scores))
    return exp_scores / np.sum(exp_scores)
