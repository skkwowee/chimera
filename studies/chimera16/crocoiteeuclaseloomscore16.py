"""Slot and landmark tests of aim, spacing, timing, recent reports and responder identity."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseloommodel16 import tasks
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    p = read("pair", store)
    z = read("anchor", store)
    q = read("model", store)
    names = list(tasks(p))
    y = np.column_stack(list(tasks(p).values()))
    u = p["u"]
    many = p["g"] != p["wrong"]
    groups = dict(
        all=u >= 0,
        multi=many,
        clear=p["clear"],
        blocked=~p["clear"],
        close=p["spacing"] < 400,
        far=p["spacing"] >= 400,
        quiet=~p["own"][:, 0],
    )
    tags = ["gap", "path", "aim", "wrong", "stale", "arc", "cue", "rotate", "current"]
    tests = [("aim", t) for t in tags if t != "aim"] + [("path", "gap"), ("cue", "rotate"), ("current", "path")]
    for k, _, _ in folds(b, src):
        preds = {t: np.column_stack([q[k + t + task] for task in names]) for t in tags}
        err = {tag: (prob - y) ** 2 for tag, prob in preds.items()}
        for scope, mask in groups.items():
            compare(rows, d, p["r"], mask, 0, scope, k[:-1], err, tests, names)
        for col, name in enumerate(names[:2]):
            active = np.unique(u[many & y[:, col]])
            ranked = {}
            for tag, prob in preds.items():
                # Fractional credit for ties at the highest score.
                ranked[tag] = np.array(
                    [[1 - y[(u == a) & (prob[:, col] == prob[u == a, col].max()), col].mean()] for a in active]
                )
            compare(rows, d, r[z["i"][active]], active >= 0, 0, "top_miss", k[:-1], ranked, tests, [name])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
