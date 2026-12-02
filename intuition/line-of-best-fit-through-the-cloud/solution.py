def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    numer, denom = 0, 0
    for x, y in zip(xs, ys):
        numer += x * y
        denom += x * x
    return numer / denom
