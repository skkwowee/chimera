"""Dioptase. Preserve each slot's survival mass by paired loss count.

Regenerate the four factor models. Require the compact archive to
match exactly and keep only the additional 36 by 10 joint marginals.
Compute from each full held casualty distribution. No inference from
observed deaths. Development spectator data only.
"""

import numpy as np
from allanitenet16 import MATRIX, SETS, SPLIT
from dioptasenet16 import OUT, Health, design, future, run, save, setup
from dioptasenet16 import path as old


def path(s, k="factor"):
    return OUT / f"dioptasemass-{s}-{k}-local.npz"


def summarize(t, v, p):
    # Member i survives if live now and absent from the death set.
    weights = (MATRIX[:, :, None] * (1 - SETS[:, None])).reshape(1024, -1)
    mass = p[:, :1024].astype(float)
    mass /= mass.sum(1, keepdims=True)
    joint = (mass @ weights).reshape(len(p), 36, 10) * t["live"][:, None]
    result = save(t, v, p)
    np.testing.assert_allclose(joint.sum(1) + result["death"], t["live"], atol=1e-6)
    return dict(joint=joint.astype("f"), **result)


if __name__ == "__main__":
    run(path, lambda s: ("factor",), setup, design, Health, summarize, future, 1695)
    for s in SPLIT:
        with np.load(path(s)) as a, np.load(old(s, "factor")) as b:
            for k in b.files:
                np.testing.assert_array_equal(a[k], b[k])
