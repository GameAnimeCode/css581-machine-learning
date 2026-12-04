"""
Task IV: decision trees, k-nearest neighbors, and one-vs-rest SVMs on USPS digits.

For every variation report accuracy, a 10 x 10 confusion matrix, fit and predict
time (time.perf_counter around each), the worst-recall digit, and the digits it is
most often confused with.
"""

import time

import numpy as np

from common import load_usps, to_digit


def timed_fit_predict(model, X_train, y_train, X_test):
    """Fit and predict, returning (predictions, fit seconds, predict seconds)."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_s = time.perf_counter() - start
    return y_pred, fit_s, predict_s


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, confusion matrix (digits 0 to 9), worst-recall digit, confusions."""
    raise NotImplementedError  # TODO


class KNNFromScratch:
    """k-nearest neighbors with Euclidean distance and optional 1/d weighting."""

    def __init__(self, k: int = 3, weighted: bool = False):
        self.k = k
        self.weighted = weighted

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNFromScratch":
        raise NotImplementedError  # TODO: lazy learner, store the training data

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError  # TODO: vectorized distances, vote among k


def run_decision_trees(X_train, y_train, X_test, y_test) -> list[dict]:
    """Compare criterion, max_depth/max_leaf_nodes, min_samples_split/leaf."""
    raise NotImplementedError  # TODO


def run_knn(X_train, y_train, X_test, y_test) -> list[dict]:
    """At least three k values, a distance-weighted variant, and the scratch kNN."""
    raise NotImplementedError  # TODO


def run_svm(X_train, y_train, X_test, y_test) -> list[dict]:
    """One-vs-rest SVC: linear kernel against polynomial kernels."""
    raise NotImplementedError  # TODO


def main() -> None:
    X_train, X_test, y_train, y_test = load_usps()
    print(
        f"Task IV: train {X_train.shape}, test {X_test.shape}, "
        f"digits {np.unique(to_digit(y_train)).tolist()}"
    )
    # TODO: run the three families, print the per-variation results and a
    # training-time comparison table.


if __name__ == "__main__":
    main()
