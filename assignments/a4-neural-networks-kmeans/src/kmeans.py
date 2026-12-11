"""
Problem 2, Task 1: K-means written with NumPy (no packaged estimator).

Minimizes J = sum_j sum_{x in C_j} ||x - mu_j||^2 with Euclidean assignment and
arithmetic-mean centroid updates. Running this file clusters the tau = 0.43
voxels with k = 4, prints inertia, iteration count, and cluster sizes, and saves
a labeled 3D figure.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from common import N_RESTARTS, SEED, load_density, threshold_points
from plotting import save, scatter_clusters

MAX_ITER = 300
TOL = 1e-6  # stop when no centroid moves more than this (angstroms)


@dataclass
class KMeansResult:
    labels: np.ndarray  # (n,) cluster index per point
    centroids: np.ndarray  # (k, 3)
    inertia: float  # final objective J
    n_iter: int  # iterations until convergence
    seed: int  # seed of the run that produced this result

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=len(self.centroids))


def init_centroids(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Initial centroids. TODO: choose (e.g. k-means++) and report it."""
    raise NotImplementedError


def assign(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid for each point (squared Euclidean distance)."""
    raise NotImplementedError  # TODO: vectorized (n, k) distance matrix


def update(
    X: np.ndarray, labels: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Mean of each cluster's points.

    TODO: empty-cluster handling, e.g. reseed an empty cluster at the point
    farthest from its centroid, and report the rule.
    """
    raise NotImplementedError


def inertia(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> float:
    """The objective J."""
    raise NotImplementedError  # TODO


def kmeans(X: np.ndarray, k: int, seed: int) -> KMeansResult:
    """One run: initialize, then alternate assign and update until converged."""
    raise NotImplementedError  # TODO: stop on TOL or MAX_ITER, record n_iter


def kmeans_restarts(
    X: np.ndarray, k: int, n_restarts: int = N_RESTARTS, base_seed: int = SEED
) -> KMeansResult:
    """Best of n_restarts runs (seeds base_seed, base_seed + 1, ...) by inertia."""
    raise NotImplementedError  # TODO


def main() -> None:
    tau, k = 0.43, 4
    points, _, _ = threshold_points(load_density(), tau)
    result = kmeans_restarts(points, k)
    print(f"Task 1: tau={tau}, k={k}, n={len(points)}")
    print(
        f"inertia={result.inertia:.2f}  iterations={result.n_iter}  "
        f"seed={result.seed}"
    )
    print(f"cluster sizes={result.sizes.tolist()}")

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    scatter_clusters(ax, points, result.labels, f"K-means, k = {k}, τ = {tau}")
    save(fig, "task-1-kmeans.png")


if __name__ == "__main__":
    main()
