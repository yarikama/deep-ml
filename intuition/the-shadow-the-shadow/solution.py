import math

def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    dot_prod = sum(i * j for i, j in zip(arrow, direction))
    dir_len = math.sqrt(sum(i ** 2 for i in direction))
    return dot_prod / dir_len


