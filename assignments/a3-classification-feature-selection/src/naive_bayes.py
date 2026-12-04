"""
Task II: categorical Naive Bayes on the laptop data.

Row 1 of the test set is worked by hand in the notes (figures/task-2-1.png). This
script computes the same quantities for all ten test rows so the report table can
be filled in and checked against the hand calculation.
"""

from fractions import Fraction

from common import load_laptops

FEATURES = ["Manufacturer", "RAM", "CAPACITY", "WARRANTY", "BATTERY", "COST"]
LABEL = "BUY"
CLASSES = ["YES", "NO"]


def priors(train: list[dict[str, str]]) -> dict[str, Fraction]:
    """P(y) for each class, e.g. P(YES) = 29/50."""
    raise NotImplementedError  # TODO


def likelihood(
    train: list[dict[str, str]], feature: str, value: str, cls: str
) -> Fraction:
    """P(feature = value | y = cls) as count/total, no smoothing."""
    raise NotImplementedError  # TODO


def class_score(train: list[dict[str, str]], row: dict[str, str], cls: str):
    """Unnormalized score P(y) * prod_j P(x_j | y); also return the factors."""
    raise NotImplementedError  # TODO


def main() -> None:
    train, test = load_laptops()
    print(f"Task II: {len(train)} training rows, {len(test)} test rows")
    # TODO: for each test row print the prior, every factor, both class scores,
    # and the predicted class; then accuracy, precision, and recall with YES as
    # the positive class.


if __name__ == "__main__":
    main()
