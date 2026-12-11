"""
CSS 581 Assignment 4: Artificial Neural Networks and K-means Clustering.

Runs Problem 1 and every Problem 2 task in order. Each module also runs on its
own, e.g. python .../src/kmeans.py. Figures go to figures/ and result tables to
results/ in the assignment folder.

Run from the repository root with the virtual environment active:
    python assignments/a4-neural-networks-kmeans/src/main.py
"""

import cluster_study
import kmeans
import postprocess
import thresholds
import xor_network


def main() -> None:
    xor_network.main()
    kmeans.main()
    thresholds.main()
    cluster_study.main()
    postprocess.main()


if __name__ == "__main__":
    main()
