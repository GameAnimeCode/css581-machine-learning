#!/usr/bin/env python3
"""Minimal student starter for loading and inspecting the Assignment 4 data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_points(data_path: Path, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    with np.load(data_path, allow_pickle=False) as archive:
        density = archive["density"]
        voxel_size = archive["voxel_size_xyz"]
        origin = archive["origin_xyz"]

    indices_zyx = np.argwhere(density >= threshold)
    coordinates_xyz = indices_zyx[:, [2, 1, 0]] * voxel_size + origin
    values = density[tuple(indices_zyx.T)]
    return coordinates_xyz, values


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data/1oaiA00_density.npz")
    parser.add_argument("--threshold", type=float, default=0.43)
    args = parser.parse_args()

    points, values = load_points(args.data, args.threshold)
    print(
        f"threshold={args.threshold:.2f}; points={len(points)}; "
        f"density range=[{values.min():.4f}, {values.max():.4f}]"
    )

    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(points[:, 0], points[:, 1], points[:, 2], c=values, s=7, cmap="viridis")
    axis.set(xlabel="x (Angstrom)", ylabel="y (Angstrom)", zlabel="z (Angstrom)")
    axis.set_title(f"Density voxels at threshold {args.threshold:.2f}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

