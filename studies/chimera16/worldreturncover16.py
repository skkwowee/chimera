"""Does a teammate cover the specific enemy threatening the shooter? Development only."""

import numpy as np
from scipy.special import expit
from worldbroad16 import fit
from worldpoolthird16 import main as run
from worldreturntransfer16 import source_labels


def cover(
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
):
    repeat = np.flatnonzero(role[:, 0])
    src, ii = np.unique(row[repeat], return_index=True)
    j = repeat[ii]
    assert np.isin(np.flatnonzero(eligible), src).all()
    assert not w[fold[eligible], np.flatnonzero(eligible)].any()
    lethal = source_labels(t, delta, src, p[j])
    # Other teammates targeting q, excluding p's own sight line.
    rev = idx[row, q, p]
    assert (rev >= 0).all()

    def allies(v):
        a = others(v[rev])[rev]
        group = row * 10 + q
        np.testing.assert_allclose(a, np.bincount(group, v)[group] - v, atol=1e-9)
        return a

    access, aim = z[:, 2], z[:, 3]
    support = allies(z[:, 1])
    line = allies(z[:, 0])
    terms = np.c_[access, aim, support, line, aim * support, access * line, access * support, aim * line]
    pooled = np.column_stack([others(f) for f in terms.T])
    np.testing.assert_allclose(pooled[:, :2], detail[:, 5:7])

    def features(counts, values):
        # Mean match under a uniform permutation of surviving opponents.
        a, b, c, d = values[:, :4].T
        chance = np.c_[b * c, a * d, a * c, b * d] / counts[:, 1:2].clip(1)
        residual = values[:, 4:] - chance
        np.testing.assert_allclose(residual[counts[:, 1] <= 1], 0, atol=1e-8)
        return np.c_[counts, values[:, :4], chance, residual]

    counts = base[j, :3].copy()
    counts[:, 1] += 1
    source = features(counts, pooled[j] + terms[j])
    target = features(base[:, :3], pooled)

    def model(name, extra, rotate=False):
        cols = [0, 1, 2, 3, 4] + extra
        co = fit(source[:, cols], lethal, np.arange(len(src)), w[:, src], True, pen=30)[fold[row]]
        prob = expit((target[:, cols] * co).sum(1)) * possible
        assess(name, prob, prob)
        if rotate:
            assess(name + "Swap", prob[swap], prob[swap])

    model("incoming", [])
    model("support", [5, 6])
    model("chance", [5, 6, 7, 8, 9, 10])
    model("aligned", list(range(5, 15)), True)
    model("aimNull", [5, 7])
    model("aimMatch", [5, 7, 11], True)
    model("lineNull", [6, 8])
    model("lineMatch", [6, 8, 12])
    return [(key, "incoming") for key in ["support", "chance", "aligned", "aimMatch", "lineMatch"]] + [
        ("aligned", "chance"),
        ("aimMatch", "aimNull"),
        ("lineMatch", "lineNull"),
        ("aligned", "alignedSwap"),
        ("aimMatch", "aimMatchSwap"),
    ]


if __name__ == "__main__":
    run(prefix="worldreturncover16", transfer=cover)
