"""
Task III Part 1: wrapper score function for logistic-regression feature selection.
"""

import numpy as np

from common import load_heart

SEEDS = range(1, 11)
N_TRAIN = 200  # remaining 70 samples are the test set


def featureSubsetScore(X_subset: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return mean training and test accuracy over seeds 1, ..., 10."""
    # TODO: for each seed, permute, split 200/70, fit unregularized logistic
    # regression, record train and test accuracy at threshold 0.5, then
    # return trainScoreMean, testScoreMean.
    raise NotImplementedError


def main() -> None:
    X, y = load_heart()
    checks = [
        ("all 13 features", np.arange(13), (0.8660, 0.8171)),
        ("features [1, 3, 5] (one-based)", [0, 2, 4], (0.7280, 0.7143)),
    ]
    for name, cols, expected in checks:
        train, test = featureSubsetScore(X[:, cols], y)
        print(f"{name}: ({train:.4f}, {test:.4f})  expected {expected}")


if __name__ == "__main__":
    main()
