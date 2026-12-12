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

## AI Use

I used an AI coding assistant on this assignment, as follows.

**Problem 2 Code:** Code the AI wrote is labeled. Each module docstring has an "AI:" note, and the functions or blocks are marked `# AI`. That covers all of `src/common.py` and `src/plotting.py`, plus the figure functions in the other files and the cluster matching in `src/postprocess.py`. The rest of the code (the K-means loop, the threshold and cluster-count experiments, and the post-processing) is mine; though AI did scaffold it.
