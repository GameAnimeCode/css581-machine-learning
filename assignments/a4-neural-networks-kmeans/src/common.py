"""
Shared paths, settings, and data loading for Assignment 4.

Every path resolves against the assignment folder, so the scripts run the same
from the repository root or from inside the assignment folder, and the data file
is referred to by a relative path, never a machine-specific one.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSIGNMENT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = ASSIGNMENT_DIR / "data" / "1oaiA00_density.npz"

THRESHOLDS = (0.43, 0.46, 0.49)  # required tau values (Task 2 and Task 3)
K_VALUES = (3, 4, 5)  # required cluster counts (Task 3)
SEED = 581  # base seed; restart r uses SEED + r
N_RESTARTS = 10  # K-means initializations per setting, best inertia kept


@dataclass(frozen=True)
class DensityMap:
    """The density archive. density is indexed [iz, iy, ix]."""

    density: np.ndarray  # (81, 77, 78) float32
    voxel_size_xyz: np.ndarray  # (sx, sy, sz) in angstroms
    origin_xyz: np.ndarray  # (ox, oy, oz) in angstroms


def figures_dir() -> Path:
    """Folder for saved figures: the assignment's figures/ folder."""
    folder = ASSIGNMENT_DIR / "figures"
    folder.mkdir(exist_ok=True)
    return folder


def results_dir() -> Path:
    """Folder for generated result tables (CSV) used by the report."""
    folder = ASSIGNMENT_DIR / "results"
    folder.mkdir(exist_ok=True)
    return folder


def load_density() -> DensityMap:
    """Load the NPZ archive without pickle and check the axis order."""
    with np.load(DATA_FILE, allow_pickle=False) as archive:
        if str(archive["axis_order"]) != "zyx":
            raise ValueError(f"unexpected axis order {archive['axis_order']!r}")
        return DensityMap(
            density=archive["density"],
            voxel_size_xyz=archive["voxel_size_xyz"].astype(float),
            origin_xyz=archive["origin_xyz"].astype(float),
        )


def threshold_points(
    dmap: DensityMap, tau: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Voxels with density >= tau, the set S_tau in the handout.

    Returns (points, values, indices): points (n, 3) physical (x, y, z) in
    angstroms from x = origin + spacing * (ix, iy, iz), values (n,) the density
    at each voxel, and indices (n, 3) the (iz, iy, ix) array locations, kept for
    grid-based steps such as connected components. Zero-valued and discarded
    voxels never enter the point set.
    """
    indices = np.argwhere(dmap.density >= tau)
    points = dmap.origin_xyz + dmap.voxel_size_xyz * indices[:, ::-1]
    values = dmap.density[tuple(indices.T)]
    return points, values, indices
