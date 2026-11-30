def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    # Your code here
    x_sum, x_y_sum = 0, 0
    
    for X, Y in data:
      if (X, Y) == (x, y):
        x_y_sum += 1
      if X == x:
        x_sum += 1

    if x_sum == 0:
      return 0.0

    return x_y_sum / x_sum
