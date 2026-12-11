"""
Problem 1: the threshold network in Figure 1 and the XOR problem.

X3 = step(X1 + X2 - 1.5)
X4 = step(X1 + X2 - 2 * X3 - 0.5)

Prints the truth table for part (a) and saves the decision-boundary plots for
parts (b) and (c) over a region wider than the unit square.
"""

import numpy as np

W_HIDDEN, T_HIDDEN = (1.0, 1.0), 1.5  # X1, X2 -> X3
W_OUT, W_SKIP, T_OUT = -2.0, (1.0, 1.0), 0.5  # X3 -> X4, X1, X2 -> X4
PLANE = (-1.5, 2.5)  # plotted range for both X1 and X2


def step(net: np.ndarray) -> np.ndarray:
    """Threshold unit: 1 where net >= 0, else 0."""
    # TODO: state in the report which side of net = 0 the boundary falls on.
    raise NotImplementedError


def forward(x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (X3, X4) for inputs of any matching shape."""
    raise NotImplementedError  # TODO


def truth_table() -> None:
    """Print X1, X2, X3, X4 for the four binary inputs and check X4 = X1 XOR X2."""
    raise NotImplementedError  # TODO


def plot_boundaries() -> None:
    """
    Save figures/problem-1-x3-boundary.png and problem-1-x4-boundary.png.

    Shade the X3 = 1 and X4 = 1 regions over PLANE, draw the boundary lines,
    and mark the four XOR inputs.
    """
    raise NotImplementedError  # TODO


def main() -> None:
    print("Problem 1: threshold network and XOR")
    truth_table()
    plot_boundaries()


if __name__ == "__main__":
    main()
