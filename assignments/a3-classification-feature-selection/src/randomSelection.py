"""
Task III Part 2: random wrapper search over feature subsets.
"""

import numpy as np

from common import load_heart
from featureSubsetScore import featureSubsetScore

K_VALUES = range(1, 8)
N_TRIALS = 1000


def random_subset(seed: int, n_features: int, k: int) -> np.ndarray:
    """k distinct feature indices drawn after resetting the generator with seed."""
    # TODO: decide on the generator (the legacy RandomState matches the
    # featureSubsetScore permutation convention) and state it in the report.
    raise NotImplementedError


def best_subset(X: np.ndarray, y: np.ndarray, k: int):
    """Return (best test score, its train score, zero-based feature indices)."""
    raise NotImplementedError  # TODO


def main() -> None:
    X, y = load_heart()
    print(f"Task III Part 2: random search, {N_TRIALS} trials per k")
    # TODO: loop over K_VALUES, print k, best test score, train score, and the
    # subset in one-based feature numbers (Appendix A numbering).


if __name__ == "__main__":
    main()
