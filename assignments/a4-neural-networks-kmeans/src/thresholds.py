"""
Problem 2, Task 2: threshold experiment.

For each tau, count the retained voxels and show how the apparent structures
change (e.g. maximum-intensity projections and a 3D scatter per threshold).
"""

from common import THRESHOLDS, load_density, threshold_points


def main() -> None:
    dmap = load_density()
    print("Task 2: retained voxels per threshold")
    for tau in THRESHOLDS:
        points, _, _ = threshold_points(dmap, tau)
        print(f"tau={tau:.2f}  voxels={len(points)}")
    # TODO: write results/thresholds.csv and save figures/task-2-thresholds.png.


if __name__ == "__main__":
    main()
