# CSS 581 Assignment 4: Artificial Neural Networks and K-means Clustering

The report is `writeup.pdf`. The Python source reproduces every figure and table in it.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

From this folder:

```bash
python src/main.py
```

This runs Problem 1 and then every Problem 2 task in order. Figures are written to `figures/` and result tables to `results/`. Each task also runs on its own, for example `python src/kmeans.py`.

| File | Contents |
| --- | --- |
| `src/xor_network.py` | Problem 1 truth table and decision-boundary plots |
| `src/kmeans.py` | K-means written with NumPy (Task 1) |
| `src/thresholds.py` | Threshold experiment (Task 2) |
| `src/cluster_study.py` | Cluster-count study over the nine settings (Task 3) |
| `src/postprocess.py` | Post-processing to four groups (Task 3) |
| `src/common.py` | Data loading, coordinates, and shared settings |
| `src/plotting.py` | Shared 3D plotting |
| `src/inspect_dataset.py` | Data-inspection starter supplied with the assignment |

The data file `data/1oaiA00_density.npz` is loaded by a path relative to the source files, so the program runs from any working directory.
