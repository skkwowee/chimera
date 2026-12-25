"""Which shooter and opponent cues transfer across kills? Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldbroad16 import fit
from worldpoolthird16 import main as run
from worldreturntransfer16 import transfer


def audit(source, target, lethal, src, row, possible, w, fold, swap, assess):
    groups = {
        "hp": [3],
        "flash": [4],
        "motion": [5, 6],
        "distance": [7],
        "sight": [8, 9, 10],
        "fire": [11],
        "damage": [12],
    }
    assert source.shape[1] == target.shape[1] == 13
    counts = [0, 1, 2]
    allcols = list(range(13))
    np.testing.assert_array_equal(target[:, counts], target[swap][:, counts])

    def model(name, cols):
        beta = fit(source[:, cols], lethal, np.arange(len(src)), w[:, src], True, pen=30)[fold[row]]

        def score(label, features):
            prob = expit((features * beta).sum(1)) * possible
            assess(label, prob, prob)

        score(name, target[:, cols])
        if name == "source":
            for key, block in groups.items():
                wrong = target.copy()
                wrong[:, block] = target[swap][:, block]
                score("swap_" + key, wrong)

    model("source", allcols)
    model("counts", counts)
    tests = [("source", "counts"), ("source", "full")]
    for key, block in groups.items():
        model("only_" + key, counts + block)
        model("omit_" + key, [i for i in allcols if i not in block])
        tests.extend([("only_" + key, "counts"), ("source", "omit_" + key), ("source", "swap_" + key)])
    return tests


if __name__ == "__main__":
    run(prefix="worldreturncue16", transfer=partial(transfer, audit=audit))
