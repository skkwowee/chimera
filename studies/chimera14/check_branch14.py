"""Check factorization, task masks and immunity to held labels."""

import numpy as np
from search14 import branches, compose, tree_fit


def main():
    truth = np.arange(-1, 5)
    labels = branches(truth)
    np.testing.assert_array_equal(
        labels, [[-1, 0, 0, 0, 1, 1], [-1, -1, -1, -1, 0, 1], [-1, 1, 0, 1, -1, -1], [-1, 0, -1, 1, -1, -1]]
    )
    np.testing.assert_array_equal(compose(*[t[1:].clip(min=0) for t in labels]), np.eye(5))
    rng = np.random.default_rng(14)
    x = rng.normal(size=(1200, 6))
    y = rng.integers(0, 5, len(x))
    tr, te = np.arange(1000), np.arange(1000, 1200)

    def predict():
        return tree_fit("branchW", "endpoint", x, y, tr, te, 7, [2, 4], np.ones(len(y)))

    p = predict()
    y[te] = -1
    np.testing.assert_array_equal(p, predict())
    np.testing.assert_allclose(p.sum(-1), 1)
    print("Conditional labels, endpoint order, normalization and held-label isolation passed")


if __name__ == "__main__":
    main()
