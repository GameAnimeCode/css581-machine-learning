"""
Task III Part 1: wrapper score function for logistic-regression feature selection.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import load_heart

SEEDS = range(1, 11)
N_TRAIN = 200  # remaining 70 samples are the test set


def featureSubsetScore(X_subset, y):
    """Return mean training and test accuracy over seeds 1, ..., 10."""
    train_scores = []
    test_scores = []

    for seed in SEEDS:
        # Shuffle the row numbers.
        random_numbers = np.random.RandomState(seed).rand(len(y))
        shuffled_rows = np.argsort(random_numbers, kind="stable")
        train_rows = shuffled_rows[:N_TRAIN]
        test_rows = shuffled_rows[N_TRAIN:]

        # Turn off regularization.
        model = LogisticRegression(C=np.inf, max_iter=10000)
        model.fit(X_subset[train_rows], y[train_rows])

        # Score with a 0.5 threshold.
        train_scores.append(model.score(X_subset[train_rows], y[train_rows]))
        test_scores.append(model.score(X_subset[test_rows], y[test_rows]))

    return np.mean(train_scores), np.mean(test_scores)


def main() -> None:
    X, y = load_heart()
    checks = [
        ("all 13 features", np.arange(13), (0.8660, 0.8171)),
        ("features [1, 3, 5] (one-based)", [0, 2, 4], (0.7280, 0.7143)),
    ]
    for name, cols, expected in checks:
        train, test = featureSubsetScore(X[:, cols], y)
        print(
            f"{name}: ({train:.4f}, {test:.4f})  "
            f"expected ({expected[0]:.4f}, {expected[1]:.4f})"
        )


if __name__ == "__main__":
    main()
