"""
Problem 2, Task 3.1 and 3.2: K-means over tau in THRESHOLDS and k in K_VALUES.

For each of the nine settings, keep the best of N_RESTARTS runs and record the
objective plus at least one more diagnostic. Candidates:
  - connected components per cluster on the voxel grid (scipy.ndimage.label),
    which flags clusters that hold disconnected regions;
  - elongation per cluster, the ratio of the top two PCA eigenvalues, since a
    single helix is a rod;
  - silhouette score.
"""

import numpy as np

from common import K_VALUES, N_RESTARTS, THRESHOLDS
from kmeans import KMeansResult


def diagnostics(
    points: np.ndarray, indices: np.ndarray, result: KMeansResult
) -> dict:
    """Extra structural or quantitative diagnostics for one clustering."""
    raise NotImplementedError  # TODO


def run_study() -> list[dict]:
    """One row per (tau, k): n, inertia, n_iter, sizes, and diagnostics."""
    raise NotImplementedError  # TODO


def main() -> None:
    print(f"Task 3: cluster-count study, {N_RESTARTS} restarts per setting")
    print(f"thresholds={THRESHOLDS}  k={K_VALUES}")
    # TODO: rows = run_study(); write results/cluster_study.csv; print the
    # table; save figures/task-3-grid.png (3 x 3, same view in every panel).


if __name__ == "__main__":
    main()
