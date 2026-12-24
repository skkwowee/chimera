"""Estimate a three-way preterminal hit mark, then integrate the trained conversion model."""

import numpy as np
from crocoiteeuclasetartanduel16 import data, designs, expit, folds, pairs, pop, predict, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("hit", store)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    r = a["r"][i]
    left, right = z["gun"][e], z["gun"][rev]
    first = left < right
    lead = a["dt"][i] - np.minimum(left, right)
    opts = dict(designs(a, f, e, rev))
    x = np.c_[opts["history"], z["gunpast"][e] - z["gunpast"][rev]]
    h = f["sender"]
    score = f["focus"]
    context = np.c_[
        f["near"][e],
        f["clear"][e] | f["clear"][rev],
        np.maximum(score[e], score[rev]),
        np.minimum(score[e], score[rev]),
        np.abs(x),
        f["space"][h[e], 1:3],
    ]
    out = {}
    for k, tr, te in folds(b, a["src"][i]):
        out[k + "direct"] = predict(x, y, r, yes, tr, te)[0]
        for gap in [0, 1, 8, 16]:
            occurs = (lead >= gap) & (left != right)
            mark = np.where(occurs, np.where(first, 1.0, -1.0), 0)
            chance = predict(context, occurs, r, yes, tr, te)[0]
            side = predict(x, first, r, yes & occurs, tr, te, 40)[0]
            _, coef = predict(np.c_[x, mark], y, r, yes, tr, te)
            logit = coef[te, 0] + np.einsum("ij,ij->i", coef[te, 1:-1], x)
            w = coef[te, -1]
            plus, minus, zero = expit(logit + w), expit(logit - w), expit(logit)
            val = chance * (plus * side + minus * (1 - side)) + (1 - chance) * zero
            out[k + "integrated" + str(gap)] = val
            # The following two diagnostics contain future information on realized duels only.
            out[k + "oracle" + str(gap)] = np.where(yes, expit(logit + w * mark), np.nan)
            out[k + "occurs" + str(gap)] = np.where(
                yes, np.where(occurs, plus * side + minus * (1 - side), zero), np.nan
            )
        print(k, flush=True)
    np.savez(store("prior"), **out)


if __name__ == "__main__":
    main()
