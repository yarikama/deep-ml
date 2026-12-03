import numpy as np

def type_vectors(hidden, words):
    """Sorted vocabulary and the mean hidden vector of each word over all its occurrences."""
    hidden = np.asarray(hidden, dtype=float)
    vocab = sorted(set(words))
    word_to_idx = {w: i for i, w in enumerate(vocab)}

    shape = (len(vocab), hidden.shape[1])
    sums = np.zeros(shape, dtype=float)
    counts = np.zeros(len(vocab), dtype=float)

    for h, w in zip(hidden, words):
        idx = word_to_idx[w]
        sums[idx] += h
        counts[idx] += 1

    means = sums / counts[:, None]
    return vocab, means

def nearest_type(vec, vocab, means, exclude=()):
    """The word whose mean vector is closest (Euclidean) to vec, skipping excluded words."""
    vec = np.asarray(vec, dtype=float)
    means = np.asarray(means, dtype=float)

    exclude_set = set(exclude)

    dists = np.linalg.norm(means - vec, axis=1)
    for i, w in enumerate(vocab):
        if w in exclude_set:
            dists[i] = np.inf

    return vocab[int(np.argmin(dists))]
