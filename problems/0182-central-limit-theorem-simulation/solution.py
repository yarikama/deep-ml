import numpy as np

def simulate_clt(distribution: str, n: int, runs: int = 10000, seed: int = 42) -> dict:
    """
    Simulate the Central Limit Theorem.

    Args:
        distribution (str): The distribution to sample from ('uniform', 'exponential', 'bernoulli').
        n (int): Sample size.
        runs (int): Number of repeated experiments.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {'mean': float, 'std': float} of the standardized sample means.
    """
    np.random.seed(seed)

    shape = (runs, n)
    if distribution == 'uniform':
        samples = np.random.uniform(0, 1, size=shape)
        mu, sigma = 0.5, np.sqrt(1/12)
    elif distribution == 'exponential':
        samples = np.random.exponential(
            scale=1.0, size = shape
        )
        mu, sigma = 1.0, 1.0
    elif distribution == "bernoulli":
        samples = (np.random.rand(runs, n) < 0.3).astype(float)
        mu, sigma = 0.3, np.sqrt(0.3 * 0.7)

    sample_means = np.mean(samples, axis=-1)
    z = (sample_means - mu) / (sigma / np.sqrt(n))

    return {
        "mean": float(np.mean(z)),
        "std": float(np.std(z)),
    }
