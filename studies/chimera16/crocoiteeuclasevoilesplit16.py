"""Replace edge orientation without changing any unordered contact probabilities."""

import numpy as np
from crocoiteeuclasevoilefit16 import data, folds, predict, read, spool, store


def main():
    b, *_ = data()
    g = read("grid", store)
    o = read("data", spool)
    z = read("race", store)
    left = np.flatnonzero(g["a"] < 5)
    right = g["reverse"][left]
    i = g["ix"][g["h"][left]]
    assert np.all(g["a"][right] >= 5)

    def diff(name):
        return g[name][left].astype(float) - g[name][right]

    base = diff("state")[:, [1, 3, 5, 6, 8, 9]]
    move = np.c_[base, diff("nowmove")]
    now = np.c_[move, diff("now")]
    opts = dict(
        state=base,
        motion=move,
        now=now,
        old=np.c_[move, diff("old")],
        swap=np.c_[move, diff("swap")],
        help=np.c_[now, diff("nowhelp")],
        damage=np.c_[now, diff("damage")],
        cue=np.c_[now, diff("nowcue")],
    )
    y = z["y"][left]
    known = y | z["y"][right]
    out = dict(y=y, known=known, left=left, right=right)
    for k, tr, te in folds(b, o["src"][i]):
        for name in ["motion", "now", "nowhelp", "swap", "old"]:
            prob = z[k + name]
            out[k + "raw" + name] = prob[left] / (prob[left] + prob[right])
        for name, x in opts.items():
            out[k + name] = np.column_stack(
                [predict(x, a, o["r"][i], tr, te, mask, 20) for a, mask in zip(y.T, known.T, strict=True)]
            )
        print(k, flush=True)
    np.savez(store("split"), **out)


if __name__ == "__main__":
    main()
