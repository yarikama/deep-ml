import numpy as np

def listen(query, keys, position):
    # query: what the word at `position` is looking for
    # keys: one row per word of the sentence, what each word is
    # position: which word is reading (0 = the first word)
    # return one share per word, future words included
    q = np.asarray(query, dtype=float)
    k = np.asarray(keys, dtype=float)

    scores = k @ q
    scores[position + 1:] = -np.inf

    exp_scores = np.exp(scores - np.max(scores))
    return exp_scores / np.sum(exp_scores)
