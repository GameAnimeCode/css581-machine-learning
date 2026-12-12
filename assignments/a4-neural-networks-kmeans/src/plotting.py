"""
Shared plotting for Problem 2.

AI: this whole file (3D scatter, projections, and figure saving) was written by
AI.

Every cluster figure uses the same camera (ELEV, AZIM) so plain K-means and the
post-processed result can be compared from the same view (Task 3.5). Group j
always gets color j of COLORS, so matched groups share a color across panels.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; the dev container has no display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from mpl_toolkits.mplot3d.axes3d import Axes3D  # noqa: E402

from common import figures_dir  # noqa: E402

ELEV, AZIM = 25, -50
COLORS = [plt.get_cmap("tab10")(i) for i in range(10)]


def new_3d_axes(fig: Figure, rows: int, cols: int, index: int) -> Axes3D:
    """Add one 3D subplot (matplotlib's add_subplot typed as Axes3D)."""
    ax = fig.add_subplot(rows, cols, index, projection="3d")
    return ax  # type: ignore[return-value]


def scatter_clusters(
    ax: Axes3D,
    points: np.ndarray,
    labels: np.ndarray,
    title: str,
    name: str = "cluster",
    legend: bool = True,
    extent: np.ndarray | None = None,
) -> None:
    """
    3D scatter of points colored by group label, with a labeled legend.

    extent is a (2, 3) array of (min, max) x, y, z; pass the same one to every
    panel of a figure so the panels share axis limits.
    """
    for j in np.unique(labels):
        member = labels == j
        ax.scatter(
            points[member, 0],
            points[member, 1],
            points[member, 2],
            s=5,
            color=COLORS[j % len(COLORS)],
            label=f"{name} {j + 1} (n={member.sum()})",
            depthshade=False,
        )
    ax.set_xlabel("x (Å)", labelpad=-2)
    ax.set_ylabel("y (Å)", labelpad=-2)
    ax.set_zlabel("z (Å)", labelpad=-2)
    ax.tick_params(labelsize=7, pad=0)
    ax.set_title(title, fontsize=10)
    ax.view_init(elev=ELEV, azim=AZIM)
    if extent is not None:
        ax.set_xlim(extent[0, 0], extent[1, 0])
        ax.set_ylim(extent[0, 1], extent[1, 1])
        ax.set_zlim(extent[0, 2], extent[1, 2])
    if legend:
        ax.legend(loc="upper left", fontsize=7, markerscale=2, frameon=False)


def extent_of(points: np.ndarray) -> np.ndarray:
    """(min, max) of x, y, z, padded by one voxel, for shared axis limits."""
    return np.array([points.min(axis=0) - 1, points.max(axis=0) + 1])


def projection_grid(volumes: list[np.ndarray], titles: list[str]) -> Figure:
    """One row per volume: maximum-intensity projections over z, y, and x."""
    fig, axes = plt.subplots(len(volumes), 3, figsize=(10, 3.2 * len(volumes)))
    axes = np.atleast_2d(axes)
    views = [
        (0, "max over z", "x index", "y index"),
        (1, "max over y", "x index", "z index"),
        (2, "max over x", "y index", "z index"),
    ]
    for row, (volume, title) in enumerate(zip(volumes, titles)):
        for col, (axis, label, xlabel, ylabel) in enumerate(views):
            ax = axes[row, col]
            ax.imshow(volume.max(axis=axis), origin="lower", cmap="magma")
            ax.set_title(f"{title}, {label}", fontsize=9)
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def save(fig: Figure, name: str) -> Path:
    """Save a figure to the assignment's figures/ folder and close it."""
    path = figures_dir() / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
