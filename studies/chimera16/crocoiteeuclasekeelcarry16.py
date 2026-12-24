"""Compare transported and local route estimates under matched folds and feature sets."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    a = read("access", store)
    w = read("route", store)
    c = read("control", store)
    p = read("pool", store)
    y = read("clock", store)["y"]
    for k, _, _ in folds(b, src):
        opts = {key[len(k) :]: val for key, val in w.items() if key.startswith(k)}
        for tag in ["core", "aim", "wrong"]:
            for wt in [0, 5, 10]:
                opts[tag + str(wt)] = p[k + tag + str(wt) + "p30"][len(src) :]
        for tag in ["route8", "gap8", "gap3", "gap70", "holder3"]:
            opts[tag] = c[k + tag]
        err = {tag: ((prob - y) ** 2)[:, None] for tag, prob in opts.items()}
        tests = [("grid3", t) for t in opts if t != "grid3"] + [
            ("core0", t) for t in ["core10", "gap3", "holder3", "gap70", "aim0", "core5"]
        ]
        for scope, mask in dict(
            all=y >= 0,
            no_attempt=~a["prior"],
            late=a["age"] >= 26 * 64,
            equal=a["live"][:, :5].sum(1) == a["live"][:, 5:].sum(1),
        ).items():
            compare(rows, d, a["r"], mask, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelcarry.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
