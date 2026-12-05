"""
Task IV: decision trees, k-nearest neighbors, and one-vs-rest SVMs on USPS digits.

For every variation report accuracy, a 10 x 10 confusion matrix, fit and predict
time (time.perf_counter around each), the worst-recall digit, and the digits it is
most often confused with.
"""

import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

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


def evaluate(name, y_true, y_pred, fit_s, predict_s):
    """Print accuracy, times, confusion matrix, and the worst-recall digit."""
    accuracy = accuracy_score(y_true, y_pred)
    matrix = confusion_matrix(y_true, y_pred, labels=range(10))

    recalls = matrix.diagonal() / matrix.sum(axis=1)
    worst = np.argmin(recalls)

    mistakes = matrix[worst].copy()
    mistakes[worst] = 0
    most_confused = np.argsort(mistakes)[::-1][:2]

    print(f"\n{name}")
    print(f"  accuracy {accuracy:.4f}, fit {fit_s:.3f} s, predict {predict_s:.3f} s")
    print("  confusion matrix:")
    print(matrix)
    print(f"  worst recall: digit {worst} ({recalls[worst]:.4f})")
    for digit in most_confused:
        print(f"    predicted as {digit}: {mistakes[digit]} times")

    return name, accuracy, fit_s, predict_s


def run_decision_trees(X_train, y_train, X_test, y_test):
    """Compare criterion, max_depth/max_leaf_nodes, min_samples_split/leaf."""
    small_tree = DecisionTreeClassifier(max_depth=3, random_state=0)
    small_tree.fit(X_train, y_train)
    print("\nReadable tree:")
    print(export_text(small_tree))

    trees = [
        ("Tree: default (gini)", DecisionTreeClassifier(random_state=0)),
        (
            "Tree: criterion=entropy",
            DecisionTreeClassifier(criterion="entropy", random_state=0),
        ),
        ("Tree: max_depth=10", DecisionTreeClassifier(max_depth=10, random_state=0)),
        (
            "Tree: max_leaf_nodes=50",
            DecisionTreeClassifier(max_leaf_nodes=50, random_state=0),
        ),
        (
            "Tree: min_samples_split=20",
            DecisionTreeClassifier(min_samples_split=20, random_state=0),
        ),
        (
            "Tree: min_samples_leaf=10",
            DecisionTreeClassifier(min_samples_leaf=10, random_state=0),
        ),
    ]

    results = []
    for name, model in trees:
        y_pred, fit_s, predict_s = timed_fit_predict(model, X_train, y_train, X_test)
        results.append(evaluate(name, y_test, y_pred, fit_s, predict_s))
    return results


def run_knn(X_train, y_train, X_test, y_test):
    """Three values of k, plus distance-weighted voting."""
    models = [
        ("kNN: k=1", KNeighborsClassifier(n_neighbors=1)),
        ("kNN: k=3", KNeighborsClassifier(n_neighbors=3)),
        ("kNN: k=5", KNeighborsClassifier(n_neighbors=5)),
        ("kNN: k=7", KNeighborsClassifier(n_neighbors=7)),
        (
            "kNN: k=5, distance-weighted",
            KNeighborsClassifier(n_neighbors=5, weights="distance"),
        ),
    ]

    results = []
    for name, model in models:
        y_pred, fit_s, predict_s = timed_fit_predict(model, X_train, y_train, X_test)
        results.append(evaluate(name, y_test, y_pred, fit_s, predict_s))
    return results


def run_svm(X_train, y_train, X_test, y_test):
    """One-vs-rest SVC: linear kernel against polynomial kernels."""
    models = [
        ("SVM: linear", OneVsRestClassifier(SVC(kernel="linear"))),
        (
            "SVM: polynomial, degree 2",
            OneVsRestClassifier(SVC(kernel="poly", degree=2, gamma=1, coef0=1)),
        ),
        (
            "SVM: polynomial, degree 3",
            OneVsRestClassifier(SVC(kernel="poly", degree=3, gamma=1, coef0=1)),
        ),
    ]

    results = []
    for name, model in models:
        y_pred, fit_s, predict_s = timed_fit_predict(model, X_train, y_train, X_test)
        results.append(evaluate(name, y_test, y_pred, fit_s, predict_s))
    return results


def main():
    X_train, X_test, y_train, y_test = load_usps()
    print(
        f"Task IV: train {X_train.shape}, test {X_test.shape}, "
        f"digits {np.unique(to_digit(y_train)).tolist()}"
    )
    y_train = to_digit(y_train)
    y_test = to_digit(y_test)

    results = []
    results += run_decision_trees(X_train, y_train, X_test, y_test)
    results += run_knn(X_train, y_train, X_test, y_test)
    results += run_svm(X_train, y_train, X_test, y_test)

    print("\nTraining-time comparison")
    print(f"{'model':<30}  {'accuracy':>8}  {'fit (s)':>8}  {'predict (s)':>11}")
    for name, accuracy, fit_s, predict_s in results:
        print(f"{name:<30}  {accuracy:>8.4f}  {fit_s:>8.3f}  {predict_s:>11.3f}")


if __name__ == "__main__":
    main()
