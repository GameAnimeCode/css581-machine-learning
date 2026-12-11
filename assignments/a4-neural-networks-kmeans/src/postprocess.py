"""
Problem 2, Task 3.3 to 3.5: post-processing toward four helices.

This runs after, and never replaces, the plain K-means experiment. The final
figure shows plain k = 4 K-means beside the post-processed four groups from
the same view (plotting.ELEV and plotting.AZIM).

TODO: design the strategy and justify it from the voxel geometry, for example
over-segment with a larger k and merge pieces that touch on the voxel grid and
share a principal axis, or split connected components along their long axis.
"""

import numpy as np

from kmeans import KMeansResult


def postprocess(
    points: np.ndarray, indices: np.ndarray, plain: KMeansResult
) -> np.ndarray:
    """Return four group labels (0 to 3) for the points."""
    raise NotImplementedError  # TODO


def main() -> None:
    print("Task 3: post-processing to four groups")
    # TODO: load tau, run plain k = 4, post-process, print group sizes, and save
    # figures/task-3-plain-vs-final.png (two panels, same view).


if __name__ == "__main__":
    main()
