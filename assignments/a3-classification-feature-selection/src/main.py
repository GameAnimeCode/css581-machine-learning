"""
CSS 581 Assignment 3: Classification, Feature Selection, and Model Comparison.

Task I is answered in the writeup. This runs Tasks II to IV in order. Each task
module also runs on its own, e.g. python .../src/featureSubsetScore.py.

Run from the repository root with the virtual environment active:
    python assignments/a3-classification-feature-selection/src/main.py
"""

import featureSubsetScore
import naive_bayes
import randomSelection
import usps_models


def main() -> None:
    naive_bayes.main()
    featureSubsetScore.main()
    randomSelection.main()
    usps_models.main()


if __name__ == "__main__":
    main()
