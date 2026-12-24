"""Hold selected reads and side fixed before choosing the source."""

import numpy as np
import pandas as pd
from crocoiteeuclasepoplinfit16 import data, folds, read, store, weave
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, f, *_ = data()
    r = n["r"]
    tick = n["tick"]
    a = read("data", weave)
    z = read("fit", store)
    t = read("field", store)
    h, j = t["h"], t["j"]
    count = f["live"].reshape(-1, 2, 5).sum(2)
    size = len(src)
    bank = np.full((len(a["r"]), 10), len(j))
    bank[h, j] = np.arange(len(j))
    rows = []
    idx = np.arange(size)

    def dense(v):
        return np.r_[v, -1][bank[:size]]

    y = dense(t["y"][:, 1].astype(float))
    early = dense(t["y"][:, 0].astype(float))
    scores = {"aim": dense(t["now"][:, 2] + 0.01 * t["now"][:, 0]), "distance": dense(t["space"][:, 8])}
    for k, _, _ in folds(b, src):
        for tag in ["now", "linedrift", "linewrong", "old", "move"]:
            scores[tag] = dense(z[k + tag][:, 0])
        for tag in ["now", "linedrift"]:
            q = scores[tag]
            best = np.where(np.repeat(count > 1, 5, axis=1), q, -1).argmax(1)
            candidates = np.flatnonzero((q[idx, best] >= 0.16) & (count[idx, best // 5] > 1))
            order = candidates[np.lexsort((tick[candidates], r[candidates]))]
            chosen = order[np.unique(r[order], return_index=True)[1]]
            mask = np.zeros(size, bool)
            mask[chosen] = True
            side = best[:, None] // 5 == np.arange(10) // 5
            picks = {key: np.where(side, p, -2).argmax(1) for key, p in scores.items()}
            vals = {key: np.c_[y[idx, slot], (y[idx, slot] + early[idx, slot])] for key, slot in picks.items()}
            for scope, ok in [("all", mask), ("disagree", mask & (best != picks["aim"]))]:
                tests = [(tag, name) for name in scores if name != tag]
                compare(rows, d, r, ok, 0, tag + scope, k[:-1], vals, tests, ["delayed", "any"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepoplincompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
