import math

def position_tag(position, length):
    # position: where the word is (0 = the first word)
    # length: how many words the sentence has
    # return a list of numbers (at most 16) to add to that word
    d_model = 16
    tag = []

    for i in range(0, d_model, 2):
        div_term = 10000 ** (i / d_model)
        tag.append(math.sin(position / div_term))
        tag.append(math.cos(position / div_term))
    return tag
