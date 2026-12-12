"""
Problem 2, Task 2
Threshold experiment

AI: the figure functions marked "# AI" and the helpers imported from common.py
and plotting.py were written by AI.
"""

import matplotlib.pyplot as plt
import numpy as np

from common import (
    THRESHOLDS,
    label_components,
    load_density,
    threshold_points,
    write_csv,
)
from plotting import (
    extent_of,
    new_3d_axes,
    projection_grid,
    save,
    scatter_clusters,
)

ALL_THRESHOLDS = (0.40, 0.43, 0.46, 0.49, 0.52)
SPECK_SIZE_LIMIT = 5  # pieces smaller than this many voxels count as specks


def analyze_threshold(dmap, tau):
    """Return the voxel count and the connected piece sizes, largest first."""
    mask = dmap.density >= tau
    pieces, n_pieces = label_components(mask)

    sizes = []
    for piece in range(1, n_pieces + 1):
        sizes.append(int(np.sum(pieces == piece)))

    sizes.sort(reverse=True)

    return int(np.sum(mask)), sizes


def plot_projections(dmap):  # AI
    """Maximum-intensity projections after each required threshold."""
    volumes = []
    for tau in THRESHOLDS:
        volumes.append(np.where(dmap.density >= tau, dmap.density, 0))
    titles = [f"τ = {tau}" for tau in THRESHOLDS]
    save(projection_grid(volumes, titles), "task-2-projections.png")


def plot_pieces(dmap):  # AI
    """3D scatter of each required threshold, colored by connected piece."""
    fig = plt.figure(figsize=(15, 5))
    extent = extent_of(threshold_points(dmap, min(THRESHOLDS))[0])
    for i, tau in enumerate(THRESHOLDS, start=1):
        points, _, indices = threshold_points(dmap, tau)
        pieces, _ = label_components(dmap.density >= tau)
        labels = pieces[tuple(indices.T)] - 1
        ax = new_3d_axes(fig, 1, len(THRESHOLDS), i)
        scatter_clusters(
            ax,
            points,
            labels,
            f"τ = {tau}: {len(points)} voxels",
            name="piece",
            extent=extent,
        )
    fig.tight_layout()
    save(fig, "task-2-pieces.png")


def main():
    dmap = load_density()
    print("Task 2: threshold experiment")
    print(f"{'tau':>5}  {'voxels':>6}  {'pieces':>6}  {'specks':>6}  sizes")

    rows = []
    for tau in ALL_THRESHOLDS:
        voxels, sizes = analyze_threshold(dmap, tau)
        n_specks = len([size for size in sizes if size < SPECK_SIZE_LIMIT])
        print(f"{tau:>5.2f}  {voxels:>6}  {len(sizes):>6}  {n_specks:>6}  {sizes}")
        rows.append([tau, voxels, len(sizes), n_specks, " ".join(map(str, sizes))])

    write_csv("thresholds.csv", ["tau", "voxels", "pieces", "specks", "sizes"], rows)
    plot_projections(dmap)
    plot_pieces(dmap)


if __name__ == "__main__":
    main()
