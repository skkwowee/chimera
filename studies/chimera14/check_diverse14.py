"""Check the greedy choice against exhaustive single-step Brier comparisons."""

import numpy as np
from diverse14 import greedy


def main():
    rng = np.random.default_rng(14)
    for classes in (2, 5):
        residual = rng.dirichlet(np.ones(classes), size=(11, 70)) - np.eye(classes)[rng.integers(classes, size=70)]
        flat = residual.reshape(len(residual), -1)
        selection = greedy(flat @ flat.T, 8)
        total = np.zeros_like(residual[0])
        for i, k in enumerate(selection, 1):
            scores = np.square((residual + total) / i).sum((1, 2))
            assert scores.argmin() == k
            total += residual[k]
    print("Binary and multiclass greedy choices verified")


if __name__ == "__main__":
    main()
