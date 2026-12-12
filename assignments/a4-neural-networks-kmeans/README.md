# CSS 581 Assignment 4: Artificial Neural Networks and K-means Clustering

The report is `writeup.pdf`. The Python source reproduces every figure and table in it.

## Setup

From the repository root:

```bash
scripts/setup-python.sh
source .venv/bin/activate
```

This installs the course-wide `requirements.txt` (NumPy, SciPy, and Matplotlib are the ones used here).

## Run

From this folder:

```bash
python src/main.py
```

This runs every Problem 2 task in order. Problem 1 is worked by hand in the report and has no code. Figures are written to `figures/` and result tables to `results/`. Each task also runs on its own, for example `python src/kmeans.py`.

| File | Contents |
| --- | --- |
| `src/kmeans.py` | K-means written with NumPy (Task 1) |
| `src/thresholds.py` | Threshold experiment (Task 2) |
| `src/cluster_study.py` | Cluster-count study over the nine settings (Task 3) |
| `src/postprocess.py` | Post-processing to four groups (Task 3) |
| `src/common.py` | Data loading, coordinates, and shared settings |
| `src/plotting.py` | Shared 3D plotting |
| `src/inspect_dataset.py` | Data-inspection starter supplied with the assignment |

The data file `data/1oaiA00_density.npz` is loaded by a path relative to the source files, so the program runs from any working directory.
