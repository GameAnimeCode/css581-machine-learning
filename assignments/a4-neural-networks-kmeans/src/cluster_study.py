"""
Problem 2, Task 3.1 and 3.2
K-means for every tau in THRESHOLDS and k in K_VALUES,
keeping the best of N_RESTARTS runs per setting.

AI: the figure function marked "# AI" and the helpers imported from common.py
and plotting.py were written by AI.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import (
    K_VALUES,
    N_RESTARTS,
    THRESHOLDS,
    count_pieces,
    load_density,
    threshold_points,
    write_csv,
)
from kmeans import run_kmeans_restarts
from plotting import extent_of, new_3d_axes, save, scatter_clusters
# Reference cores come from the pieces at tau = 0.49 in postprocess.py.
from postprocess import find_cores

MIN_CORE_FRACTION = 0.10  # min share of a core's voxels for a cluster to hold it


def count_core_overlaps(labels, core_ids, k, n_cores):
    """Count core voxels in each cluster (k x n_cores); ignores non-core voxels."""
    table = np.zeros((k, n_cores), dtype=int)

    for cluster, core in zip(labels, core_ids):
        if core > 0:
            table[cluster, core - 1] += 1

    return table


def count_structural_errors(dmap, indices, labels, core_ids, k, n_cores):
    """
    Return counts of merged clusters, split cores, and disconnected clusters.
    A cluster holds a core if it contains at least MIN_CORE_FRACTION of it.
    """
    table = count_core_overlaps(labels, core_ids, k, n_cores)
    core_sizes = table.sum(axis=0)

    # A cluster holds a core if it has at least MIN_CORE_FRACTION of that core's voxels.
    holds = (core_sizes > 0) & (table >= MIN_CORE_FRACTION * core_sizes)

    merged = 0
    for cluster in range(k):
        if np.sum(holds[cluster]) >= 2:
            merged += 1

    split = 0
    for core in range(n_cores):
        if np.sum(holds[:, core]) >= 2:
            split += 1

    disconnected = 0
    for cluster in range(k):
        if count_pieces(dmap.density.shape, indices[labels == cluster]) > 1:
            disconnected += 1

    return merged, split, disconnected


def plot_grid(results):  # AI
    """3 x 3 grid of the best clustering per setting, all from the same view."""
    fig = plt.figure(figsize=(15, 14))
    extent = extent_of(results[0][2])
    for i, (tau, k, points, labels, J) in enumerate(results, start=1):
        ax = new_3d_axes(fig, len(THRESHOLDS), len(K_VALUES), i)
        scatter_clusters(
            ax,
            points,
            labels,
            f"τ = {tau}, k = {k}, J = {J:.0f}",
            legend=False,
            extent=extent,
        )
    fig.tight_layout()
    save(fig, "task-3-grid.png")


def main():
    dmap = load_density()
    cores, n_cores = find_cores(dmap)

    print(f"Task 3: cluster-count study, best of {N_RESTARTS} restarts per setting")
    print(
        f"{'tau':>5}  {'k':>2}  {'n':>5}  {'J':>9}  {'spread':>7}  "
        f"{'merged':>6}  {'split':>5}  {'disconn':>7}  sizes"
    )

    rows = []
    plot_data = []
    for tau in THRESHOLDS:
        points, values, indices = threshold_points(dmap, tau)
        core_ids = cores[tuple(indices.T)]

        for k in K_VALUES:
            best, all_inertias = run_kmeans_restarts(points, k)
            labels, centroids, inertia, iterations, seed = best

            # Relative spread of inertia over the restarts
            spread = (all_inertias.max() - all_inertias.min()) / all_inertias.min()
            merged, split, disconnected = count_structural_errors(
                dmap, indices, labels, core_ids, k, n_cores
            )
            sizes = sorted(np.bincount(labels, minlength=k).tolist(), reverse=True)

            print(
                f"{tau:>5.2f}  {k:>2}  {len(points):>5}  {inertia:>9.1f}  "
                f"{spread:>7.1%}  {merged:>6}  {split:>5}  {disconnected:>7}  "
                f"{sizes}"
            )

            rows.append(
                [
                    tau,
                    k,
                    len(points),
                    round(inertia, 1),
                    round(spread, 4),
                    merged,
                    split,
                    disconnected,
                    " ".join(map(str, sizes)),
                ]
            )
            plot_data.append((tau, k, points, labels, inertia))

    write_csv(
        "cluster_study.csv",
        [
            "tau",
            "k",
            "n",
            "inertia",
            "spread",
            "merged",
            "split",
            "disconnected",
            "sizes",
        ],
        rows,
    )

    plot_grid(plot_data)


if __name__ == "__main__":
    main()
