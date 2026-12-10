def effect(paths):
    # paths: every route from the input to the output,
    #        each a list of its stages' rates, in order
    # return how much the output moves per 1 unit of nudge at the input
    total = 0
    for p in paths:
        curr = 1
        for r in p:
            curr *= r
        total += curr

    return total
