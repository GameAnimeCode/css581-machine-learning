"""
Shared 3D plotting for Problem 2.

Every cluster figure uses the same camera (ELEV, AZIM) so plain K-means and the
post-processed result can be compared from the same view (Task 3.5).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D

from common import figures_dir

ELEV, AZIM = 20, -60  # TODO: pick the camera angle that best separates the rods


def scatter_clusters(
    ax: Axes3D, points: np.ndarray, labels: np.ndarray, title: str
) -> None:
    """3D scatter of points colored by cluster label, with a labeled legend."""
    for j in np.unique(labels):
        member = labels == j
        ax.scatter(*points[member].T, s=6, label=f"cluster {j + 1} (n={member.sum()})")
    ax.set(xlabel="x (Å)", ylabel="y (Å)", zlabel="z (Å)", title=title)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.legend(loc="upper left", fontsize="small", markerscale=2)


def save(fig: Figure, name: str) -> Path:
    """Save a figure to the assignment's figures/ folder and close it."""
    path = figures_dir() / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
