"""
Problem 2, Task 3.3 to 3.5
Post-processing toward four helices

AI: the functions marked "# AI" (matching clusters for colors and the figure)
and the helpers imported from common.py and plotting.py were written by AI.
"""

from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import (
    THRESHOLDS,
    count_pieces,
    label_components,
    load_density,
    threshold_points,
    write_csv,
)
from kmeans import compute_inertia, run_kmeans_restarts
from plotting import extent_of, new_3d_axes, save, scatter_clusters

CORE_TAU = 0.49
MIN_CORE_VOXELS = 10


def find_cores(dmap):
    """
    Find pieces at CORE_TAU with at least MIN_CORE_VOXELS voxels.
    Returns the labeled volume (largest first, 0 elsewhere) and core count.
    """
    pieces, n_pieces = label_components(dmap.density >= CORE_TAU)

    big_pieces = []
    for piece in range(1, n_pieces + 1):
        size = np.sum(pieces == piece)

        if size >= MIN_CORE_VOXELS:
            big_pieces.append((size, piece))

    big_pieces.sort(reverse=True)

    cores = np.zeros(pieces.shape, dtype=int)

    for number, (size, piece) in enumerate(big_pieces, start=1):
        cores[pieces == piece] = number

    return cores, len(big_pieces)


def grow_cores_bfs(dmap, tau, cores):
    """
    Spread core numbers through voxels with density >= tau using 26-neighbor BFS.
    Unreached voxels stay 0.
    """
    mask = dmap.density >= tau
    grown = np.where(mask, cores, 0)

    queue = deque()
    for voxel in np.argwhere(grown > 0):
        queue.append(tuple(voxel))

    neighbor_offsets = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dz, dy, dx) != (0, 0, 0):
                    neighbor_offsets.append((dz, dy, dx))

    while queue:
        z, y, x = queue.popleft()

        for dz, dy, dx in neighbor_offsets:
            nz, ny, nx = z + dz, y + dy, x + dx
            inside = (
                0 <= nz < mask.shape[0]
                and 0 <= ny < mask.shape[1]
                and 0 <= nx < mask.shape[2]
            )

            if inside and mask[nz, ny, nx] and grown[nz, ny, nx] == 0:
                grown[nz, ny, nx] = grown[z, y, x]
                queue.append((nz, ny, nx))

    return grown


def match_clusters(labels_a, labels_b, k):  # AI
    """
    One-to-one renaming of the groups in labels_a to the groups of labels_b
    they overlap most, so the same structure gets the same number (and color).
    Returns rename, with rename[old group] = new group.
    """
    overlap = np.zeros((k, k), dtype=int)
    np.add.at(overlap, (labels_a, labels_b), 1)
    rows, cols = linear_sum_assignment(-overlap)
    rename = np.zeros(k, dtype=int)
    rename[rows] = cols
    return rename


def postprocess_clusters(dmap, tau, indices, plain_labels, cores, n_cores):
    """
    Grow groups from cores; fall back to matched K-means labels if unreached.
    Returns final labels and the fallback count.
    """
    grown = grow_cores_bfs(dmap, tau, cores)
    final = grown[tuple(indices.T)] - 1  # -1 means no core was reached

    # Fall back to matched K-means labels for voxels no core reached
    unreached = final < 0
    if np.any(unreached):
        reached = ~unreached
        rename = match_clusters(plain_labels[reached], final[reached], n_cores)
        final[unreached] = rename[plain_labels[unreached]]

    return final, int(np.sum(unreached))


def plot_plain_vs_final(results):  # AI
    """Plain k = 4 on top, post-processed groups below, same view per column."""
    fig = plt.figure(figsize=(15, 10))
    extent = extent_of(results[0][1])  # lowest tau keeps the most voxels
    for col, (tau, points, plain, final) in enumerate(results, start=1):
        ax = new_3d_axes(fig, 2, len(results), col)
        scatter_clusters(
            ax, points, plain, f"Plain K-means, k = 4, τ = {tau}", extent=extent
        )
        ax = new_3d_axes(fig, 2, len(results), len(results) + col)
        scatter_clusters(
            ax, points, final, f"Post-processed, τ = {tau}", name="helix", extent=extent
        )
    fig.tight_layout()
    save(fig, "task-3-plain-vs-final.png")


def main():
    dmap = load_density()
    cores, n_cores = find_cores(dmap)
    core_sizes = [int(np.sum(cores == c)) for c in range(1, n_cores + 1)]

    print("Task 3: post-processing to four groups")
    print(f"  cores at tau = {CORE_TAU} (>= {MIN_CORE_VOXELS} voxels): {core_sizes}")
    if n_cores != 4:
        print(f"  warning: expected 4 cores, found {n_cores}")

    print(
        f"{'tau':>5}  {'plain sizes':<22}  {'final sizes':<22}  "
        f"{'changed':>7}  {'final J':>9}  {'fallback':>8}  {'pieces':>6}"
    )

    rows = []
    plot_data = []
    for tau in THRESHOLDS:
        points, values, indices = threshold_points(dmap, tau)
        best, all_inertias = run_kmeans_restarts(points, n_cores)
        plain = best[0]

        final, n_fallback = postprocess_clusters(
            dmap, tau, indices, plain, cores, n_cores
        )

        # Line the plain clusters up with the final groups before comparing
        plain = match_clusters(plain, final, n_cores)[plain]
        changed = np.mean(plain != final)

        plain_sizes = np.bincount(plain, minlength=n_cores).tolist()
        final_sizes = np.bincount(final, minlength=n_cores).tolist()

        # K-means objective of the final groups, using each group's mean as its centroid
        final_centroids = np.zeros((n_cores, 3))
        for group in range(n_cores):
            final_centroids[group] = points[final == group].mean(axis=0)
        final_inertia = compute_inertia(points, final, final_centroids)

        pieces_per_group = []
        for group in range(n_cores):
            pieces_per_group.append(
                count_pieces(dmap.density.shape, indices[final == group])
            )

        print(
            f"{tau:>5.2f}  {str(plain_sizes):<22}  {str(final_sizes):<22}  "
            f"{changed:>7.1%}  {final_inertia:>9.1f}  {n_fallback:>8}  "
            f"{str(pieces_per_group):>6}"
        )

        rows.append(
            [
                tau,
                " ".join(map(str, plain_sizes)),
                " ".join(map(str, final_sizes)),
                round(changed, 4),
                round(final_inertia, 1),
                n_fallback,
                " ".join(map(str, pieces_per_group)),
            ]
        )

        plot_data.append((tau, points, plain, final))

    write_csv(
        "postprocess.csv",
        [
            "tau",
            "plain_sizes",
            "final_sizes",
            "changed",
            "final_inertia",
            "fallback",
            "pieces_per_group",
        ],
        rows,
    )

    plot_plain_vs_final(plot_data)


if __name__ == "__main__":
    main()
