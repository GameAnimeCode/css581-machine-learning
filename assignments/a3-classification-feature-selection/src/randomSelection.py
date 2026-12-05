"""
Task III Part 2: random wrapper search over feature subsets.
"""

import numpy as np

from common import load_heart
from featureSubsetScore import featureSubsetScore

K_VALUES = range(1, 8)
N_TRIALS = 1000


def best_subset(X, y, k):
    """Try N_TRIALS random subsets of k features and keep the best test score."""
    best_test = 0
    best_train = 0
    best_features = np.array([], dtype=int)

    for trial in range(1, N_TRIALS + 1):
        # Pick k different features.
        features = np.random.RandomState(trial).choice(13, k, replace=False)
        features = np.sort(features)

        train, test = featureSubsetScore(X[:, features], y)
        if test > best_test:
            best_test = test
            best_train = train
            best_features = features

    return best_test, best_train, best_features


def main():
    X, y = load_heart()
    print(f"Task III Part 2: random search, {N_TRIALS} trials per k")
    print("k  test    train   features (one-based)")

    for k in K_VALUES:
        test, train, features = best_subset(X, y, k)
        # Add 1 to the feature numbers to mirror Appendix A.
        one_based = (features + 1).tolist()
        print(f"{k}  {test:.4f}  {train:.4f}  {one_based}")


if __name__ == "__main__":
    main()
