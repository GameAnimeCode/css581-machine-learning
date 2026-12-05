"""
Shared paths and data loaders for Assignment 3.

Every loader resolves files against the assignment's data/ folder, so the scripts
run the same from the repository root or from inside the assignment folder.
"""

import csv
from pathlib import Path

import numpy as np

ASSIGNMENT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ASSIGNMENT_DIR / "data"

N_USPS_TRAIN = 7291  # first 7,291 rows train/validate, final 2,007 test


def figures_dir() -> Path:
    """Folder for saved figures: the assignment's figures/ folder."""
    folder = ASSIGNMENT_DIR / "figures"
    folder.mkdir(exist_ok=True)
    return folder


def load_heart() -> tuple[np.ndarray, np.ndarray]:
    """Heart data: X (270, 13) float, y (270,) int with 1 = absence, 2 = presence."""
    with np.load(DATA_DIR / "heart_python.npz", allow_pickle=False) as heart:
        X = heart["X"].astype(float)
        y = heart["y"].astype(int)
    return X, y


def load_usps() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    USPS digits split as the assignment specifies.

    Returns X_train (7291, 256), X_test (2007, 256), y_train, y_test. Labels run
    1 to 10 and show digits 0 to 9 (label 1 is digit 0, label 10 is digit 9),
    not what the assignment text says; use to_digit() for display.
    """
    with np.load(DATA_DIR / "USPS_digits_python.npz", allow_pickle=False) as usps:
        X = usps["X"].astype(float)
        y = usps["y"].astype(int)
    return X[:N_USPS_TRAIN], X[N_USPS_TRAIN:], y[:N_USPS_TRAIN], y[N_USPS_TRAIN:]


def to_digit(labels: np.ndarray) -> np.ndarray:
    """Map USPS labels to the digit they show (label 1 is digit 0)."""
    return np.asarray(labels) - 1


def load_laptops() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """
    Task II laptop records as lists of dicts keyed by the CSV header.

    Columns: Manufacturer, RAM, CAPACITY, WARRANTY, BATTERY, COST, BUY. In the test
    file BUY holds the actual label.
    """

    def read(name: str) -> list[dict[str, str]]:
        with open(DATA_DIR / name, newline="") as f:
            return [row for row in csv.DictReader(f) if any(row.values())]

    return read("laptop_train.csv"), read("laptop_test.csv")
