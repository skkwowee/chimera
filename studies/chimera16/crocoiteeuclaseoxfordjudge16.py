"""Direction and signed margin with fixed Tartan event and pair probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclaseoxfordlink16 import bundle, forecasts
from crocoiteeuclaseoxfordpool16 import data, folds, pairs, read, store, tar, weave
from crocoiteeuclasesateentime16 import OUT, compare


def judge(name, models, tests):
    b, d, src, n, f = data()
    pack = bundle()
    a = read("data", weave)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    actual = np.where(a["yes"], np.where(a["actor"] < 5, 1.0, -1.0), 0.0)
    sid = read("duel", tar)
    idx = np.flatnonzero(yes & (i < len(src)))
    order = idx[np.argsort(a["tick"][i[idx]])]
    key = a["r"][i].astype(np.int64) * 10**7 + a["tick"][i] + a["dt"][i]
    first = order[np.unique(key[order], return_index=True)[1]]
    rows = []
    for k, _, _ in folds(b, a["src"]):
        early, late = forecasts(a, k, pack)
        q = early + late
        mass = q[e] + q[rev]
        baseline = q[e] / mass
        choices = {tag[len(k) :]: p for tag, p in models.items() if tag.startswith(k)}
        choices.update(tartan=baseline, linear=sid[k + "support"])
        choices.update({"mix" + tag: (baseline + p) / 2 for tag, p in list(choices.items())})
        event = (np.bincount(i, mass) - a["yes"]) ** 2
        cond = {}
        vals = {}
        for tag, p in choices.items():
            cond[tag] = ((p - y) ** 2)[:, None]
            signed = (np.bincount(i, mass * (2 * p - 1)) - actual) ** 2
            orderloss = event + np.bincount(i, (mass * p - y) ** 2 + (mass * (1 - p) - (yes & ~y)) ** 2)
            vals[tag] = np.c_[signed, orderloss][: len(src)]
        for scope, pick in [
            ("all", idx),
            ("first", first),
            ("late", idx[a["dt"][i[idx]] > 32]),
            ("early", idx[a["dt"][i[idx]] <= 32]),
        ]:
            compare(rows, d, a["r"][i], np.isin(np.arange(len(i)), pick), 0, scope, k[:-1], cond, tests, ["direction"])
        compare(rows, d, n["r"], n["r"] >= 0, 0, "grid", k[:-1], vals, tests, ["signed", "order"])
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseoxford" + name + ".csv"), index=False, float_format="%.10f")


def main():
    tests = []
    for t in ["20", "50", "100"]:
        tests.extend(
            [
                ("core" + t, "linear"),
                ("joint" + t, "core" + t),
                ("sound" + t, "joint" + t),
                ("sound" + t, "swap" + t),
                ("joint" + t, "tartan"),
                ("mixjoint" + t, "tartan"),
                ("mixjoint" + t, "mixlinear"),
            ]
        )
    judge("judge", read("net", store), tests)


if __name__ == "__main__":
    main()
