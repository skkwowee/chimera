"""Paired comparisons on the original development grid's distinct kill landmarks."""

import pandas as pd
from crocoiteeuclasebobbinpredict16 import options, tasks
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasebobbin" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("data", store)
    t = read("task", store)
    f = read("field", store)
    p = read("predict", store)
    i, j = t["i"], t["j"]
    core = o["core"][i]
    victim = t["ally"]
    scopes = dict(
        all=core,
        peers=core & f["available"],
        ally=core & victim,
        retake=core & victim & (j >= 5),
        choice=core & victim & (j >= 5) & f["available"],
    )
    tests = [
        ("motion", "space"),
        ("motion", "prior"),
        ("motion", "wrong"),
        ("risk", "motion"),
        ("now", "space"),
        ("now", "risk"),
        ("now", "old"),
        ("now", "swap"),
        ("cue", "now"),
        ("cue", "other"),
        ("history", "now"),
    ]
    for k, _, _ in folds(b, o["src"]):
        for name, y, keep in tasks(t):
            err = {tag: ((p[k + tag + name] - y) ** 2)[:, None] for tag, _x in options(f)}
            for scope, mask in scopes.items():
                if name == "reply" and scope == "all":
                    continue
                compare(rows, d, o["r"][i], mask & keep, 32, scope, k[:-1], err, tests, [name])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebobbinscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
