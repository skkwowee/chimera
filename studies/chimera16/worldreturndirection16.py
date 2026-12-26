"""Separate new and persistent incoming aim at two observed time points. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldbroad16 import fit
from worldpoolthird16 import main as run
from worldreplysight16 import contacts
from worldreturntransfer16 import source_labels


def direction(
    split,
    meta,
    g,
    eligible,
    t,
    delta,
    row,
    p,
    q,
    alive,
    second,
    late,
    possible,
    actual,
    quick,
    slow,
    base,
    detail,
    swap,
    assess,
    total,
    x,
    z,
    role,
    dead,
    w,
    fold,
    others,
    idx,
    prior_pose,
    cache,
):
    repeat = np.flatnonzero(role[:, 0])
    src, ii = np.unique(row[repeat], return_index=True)
    j = repeat[ii]
    assert np.isin(np.flatnonzero(eligible), src).all()
    assert not w[fold[eligible], np.flatnonzero(eligible)].any()
    lethal = source_labels(t, delta, src, p[j])
    prior, design = prior_pose
    assert (delta[row] > 32).all()
    np.testing.assert_allclose(design[:, -14], z[:, 9])
    if not cache:
        cache["old"] = contacts(row, p, q, t["tick"] + delta - 16, delta - 16, prior, alive, {"update": design})[
            "flash"
        ]
        cache["pair"] = np.c_[row, p, q]
    np.testing.assert_array_equal(cache["pair"], np.c_[row, p, q])
    old = cache["old"]
    see, aim = z[:, 2], z[:, 3]
    before, previous = old[:, 2], old[:, 3]
    out = z[:, 1]
    # Current access, incoming and outgoing aim, then temporally separated access and aim.
    fields = np.c_[
        see,
        aim,
        out,
        see * (1 - before),
        see * before,
        aim * (1 - before),
        aim * before,
        previous,
        before,
        aim * previous,
        aim * out,
    ]
    grouped = np.column_stack([others(f) for f in fields.T])
    np.testing.assert_allclose(grouped[:, :3], detail[:, 4 + 1 : 4 + 4])
    source = np.c_[base[j, :3], grouped[j] + fields[j]]
    source[:, 1] += 1
    target = np.c_[base[:, :3], grouped]

    def model(name, cols, rotate=False):
        cols = [0, 1, 2] + [k + 3 for k in cols]
        co = fit(source[:, cols], lethal, np.arange(len(src)), w[:, src], True, pen=30)[fold[row]]
        prob = expit((target[:, cols] * co).sum(1)) * possible
        assess(name, prob, prob)
        if rotate:
            assess(name + "Swap", prob[swap], prob[swap])

    model("counts", [])
    model("access", [0])
    model("incoming", [0, 1], True)
    model("outgoing", [0, 2])
    model("both", [0, 1, 2], True)
    model("prior", [8, 7])
    model("new", [3, 5])
    model("held", [4, 6])
    model("separate", [3, 4, 5, 6, 2], True)
    model("history", [0, 1, 2, 7, 8, 9], True)
    model("mutual", [0, 1, 2, 10])
    return (
        [(k, "both") for k in ["incoming", "outgoing", "prior", "new", "held", "separate", "history", "mutual"]]
        + [(k, k + "Swap") for k in ["incoming", "both", "separate", "history"]]
        + [(k, "access") for k in ["incoming", "outgoing", "both"]]
        + [("both", "counts"), ("incoming", "outgoing"), ("new", "held")]
    )


if __name__ == "__main__":
    run(prefix="worldreturndirection16", transfer=partial(direction, cache={}), use_prior=True)
