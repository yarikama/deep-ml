import math

def soft_targets(scores):
    # scores: the teacher's score for [cat, fox, dog, truck] (a numpy array); higher means more likely
    # return the shares the student learns from, one per class, adding up to 1
    T = 4.0
    scaled = [s / T for s in scores]
    max_s = max(scaled)
    exps = [math.exp(s - max_s) for s in scaled]
    total = sum(exps)

    return [e / total for e in exps]
