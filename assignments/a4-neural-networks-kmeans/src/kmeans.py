"""
Problem 2, Task 1
K-means written with NumPy

AI: the plotting at the end of main() (marked "# AI") was written by AI, along
with the helpers it imports from common.py and plotting.py.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import N_RESTARTS, SEED, load_density, threshold_points
from plotting import new_3d_axes, save, scatter_clusters

MAX_ITER = 300
TOL = 1e-6  # angstroms


def init_centroids(points, k, rng):
    """Pick k different voxels at random as the starting centroids."""
    rows = rng.choice(len(points), size=k, replace=False)
    return points[rows].copy()


def assign_clusters(points, centroids):
    """Return the index of the closest centroid for every point."""
    differences = points[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    squared_distances = np.sum(differences**2, axis=2)

    return np.argmin(squared_distances, axis=1)


def update_centroids(points, labels, centroids):
    """
    Move each centroid to the mean of its points.
    Empty clusters move to the point farthest from its centroid.
    """
    new_centroids = centroids.copy()
    labels = labels.copy()

    # Squared distance from each point to its own centroid
    squared_distances = np.sum((points - centroids[labels]) ** 2, axis=1)

    for j in range(len(centroids)):
        members = points[labels == j]

        if len(members) > 0:
            new_centroids[j] = np.mean(members, axis=0)
        else:
            # Move empty cluster to the farthest point
            farthest = np.argmax(squared_distances)
            new_centroids[j] = points[farthest]
            labels[farthest] = j
            # Zero out so another empty cluster will not pick the same point
            squared_distances[farthest] = 0

    return new_centroids


def compute_inertia(points, labels, centroids):
    """Sum of squared distances from each point to its centroid."""
    return np.sum((points - centroids[labels]) ** 2)


def run_kmeans(points, k, seed):
    """One K-means run. Returns labels, centroids, inertia, and iterations."""
    rng = np.random.default_rng(seed)
    centroids = init_centroids(points, k, rng)

    iterations = 0
    for iterations in range(1, MAX_ITER + 1):
        labels = assign_clusters(points, centroids)
        new_centroids = update_centroids(points, labels, centroids)

        shift = np.max(np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1)))
        centroids = new_centroids

        if shift <= TOL:
            break

    labels = assign_clusters(points, centroids)

    return labels, centroids, compute_inertia(points, labels, centroids), iterations


def run_kmeans_restarts(points, k):
    """
    Run K-means N_RESTARTS times with consecutive seeds from SEED.
    Returns the lowest-inertia run and all inertias.
    """
    labels, centroids, inertia, iterations = run_kmeans(points, k, SEED)
    best = (labels, centroids, inertia, iterations, SEED)
    all_inertias = [inertia]

    for restart in range(1, N_RESTARTS):
        seed = SEED + restart
        labels, centroids, inertia, iterations = run_kmeans(points, k, seed)
        all_inertias.append(inertia)

        if inertia < best[2]:
            best = (labels, centroids, inertia, iterations, seed)

    return best, np.array(all_inertias)


def main():
    tau = 0.43
    k = 4
    points, values, indices = threshold_points(load_density(), tau)

    print("Task 1: K-means")
    print(
        f"  init: {k} random distinct voxels, "
        f"seeds {SEED} to {SEED + N_RESTARTS - 1}"
    )
    print(f"  restarts: {N_RESTARTS}, best inertia kept")
    print("  empty cluster: moved to the point farthest from its centroid")
    print(f"  stop: largest centroid shift <= {TOL} A, or {MAX_ITER} iterations")

    best, all_inertias = run_kmeans_restarts(points, k)
    labels, centroids, inertia, iterations, seed = best
    sizes = np.bincount(labels, minlength=k)

    print(f"tau = {tau}, k = {k}, n = {len(points)}")
    print(f"  best seed {seed}: inertia {inertia:.1f}, {iterations} iterations")
    print(f"  cluster sizes {sizes.tolist()}")
    print(
        f"  inertia over restarts: min {all_inertias.min():.1f}, "
        f"max {all_inertias.max():.1f}"
    )

    # AI: labeled 3D figure of the best run.
    fig = plt.figure(figsize=(6, 5.5))
    ax = new_3d_axes(fig, 1, 1, 1)
    scatter_clusters(ax, points, labels, f"K-means, k = {k}, τ = {tau}")
    save(fig, "task-1-kmeans.png")


if __name__ == "__main__":
    main()
