import math

def binomial_probability(n: int, k: int, p: float) -> float:
    """
    Calculate the probability of exactly k successes in n Bernoulli trials.
    
    Args:
        n: Total number of trials
        k: Number of successes
        p: Probability of success on each trial
    
    Returns:
        Probability of k successes
    """
    # Your code here
    numerator, denominator = 1, 1
    for i in range(1, k+1):
        numerator *= (n - i + 1)
        denominator *= i

    return numerator * (p ** k) * ((1-p) ** (n-k)) / denominator