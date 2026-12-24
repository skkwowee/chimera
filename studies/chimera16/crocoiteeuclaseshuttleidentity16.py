"""Condition on actual replies to evaluate who returns, independent of reply frequency."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseshuttlelaw16 import weave
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    h = read("data", weave)
    ref = read("return", weave)
    l = read("law", store)
    r = n["r"]
    j = np.arange(len(r))
    who = h["responder"][j]
    live = f["live"]
    v = h["victim"][j]
    helpers = live & (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None])
    possible = helpers.sum(1)
    kit = (helpers & h["kit"][j].astype(bool)).sum(1)
    choice = (who >= 0) & (possible >= 2)
    mixed = choice & (kit > 0) & (kit < possible)
    key = np.c_[r, n["tick"] + h["dt"][j]]
    for k, _, _ in folds(b, src):
        tags = ["pair", "now", "space", "wrong", "damage", "fixed", "old", "moved", "sound", "other", "change"]
        err = {}
        for tag in tags:
            p = ref[k + tag + "given"]
            p = p / p.sum(1, keepdims=True).clip(1e-12)
            truth = who[:, None] % 5 == np.arange(5)
            score = ((p - truth) ** 2).sum(1)
            err[tag] = score[:, None]
            if tag == "pair":
                np.testing.assert_allclose(score[choice], 1 - 1 / possible[choice])
            if tag == "now":
                q = l["q"]
                ids = l["i"][q]
                hit = (h["u"][q] == h["actor"][ids]) & (h["v"][q] == v[ids])
                np.testing.assert_allclose(l[k + tag][hit], p[ids[hit], l["j"][hit] % 5])
        for scope, mask in dict(all=choice, ct=choice & (who >= 5), mixed=mixed, t=choice & (who < 5)).items():
            tests = [("now", tag) for tag in tags if tag != "now"]
            before = len(rows)
            compare(rows, d, r, mask, 0, scope, k[:-1], err, tests, ["identity"])
            for row in rows[before:]:
                row.update(events=len(np.unique(key[mask], axis=0)))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseshuttleidentity.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
