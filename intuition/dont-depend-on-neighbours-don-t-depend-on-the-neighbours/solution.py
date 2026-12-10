import numpy as np

def normalize(batch):
    # batch: a list of examples, each a list of one layer's outputs
    # return the batch rescaled to a standard size, same shape
    eps = 1e-8
    batch = np.asarray(batch)
    mean, std = batch.mean(axis=-1, keepdims=True), batch.std(axis=-1, keepdims=True)
    return (batch - mean) / (std + eps)
