"""Cross-landmark transfer, always keeping the target populations distinct."""

import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasecleatcount16 import store as cleat
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    pooled = read("grow", store)
    sweep = read("constrain", store)
    help0 = read("help", store)
    price = read("price", wane)
    raw = read("risk", wane)
    risk = read("risk", cant)
    law = read("law", wane)
    q = read("team", cant)
    base = read("shrink", cleat)
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        delta = (
            (q[k + "one"] - law[k + "access128"] + risk[k + "onelaw"] - raw[k + "movelaw"]) * price[k + "slack128"]
        ).sum(1)
        best = (base[k + "3"] + delta).clip(0, 1)
        pred = {key[len(k) :]: val for key, val in sweep.items() if key.startswith(k)}
        pred.update({"help" + key[len(k) :]: val for key, val in help0.items() if key.startswith(k)})
        for name in ["rich", "pressure", "fake"]:
            pred[name + "30"] = pooled[k + "expanded" + name][: len(y)]
        pred["cant"] = best
        pred["half"] = (pred["pressure30"] + best) / 2
        pred["static"] = (pred["rich30"] + best) / 2
        pred["add"] = (pred["pressure30"] + delta).clip(0, 1)
        pred["replace"] = (pred["rich30"] + delta).clip(0, 1)
        pred["halfhelp"] = (pred["helpedge30"] + best) / 2
        err = {t: ((prob - y) ** 2)[:, None] for t, prob in pred.items()}
        tests = [(tag, "cant") for tag in pred if tag != "cant"] + [
            ("pressure" + p, t + p) for p in ["1", "5", "10", "30"] for t in ["rich", "fake"]
        ]
        tests.extend(
            [("helpedge30", tag) for tag in ["edge30", "helpswap30", "helplag30", "pressure30"]]
            + [
                ("cue30", "fakecue30"),
                ("half", "static"),
                ("half", "pressure30"),
                ("add", "pressure30"),
                ("replace", "rich30"),
            ]
        )
        for scope, mask in dict(
            all=y >= 0, equal=count[:, 0] == count[:, 1], multi=count.min(1) > 1, late=n["age"] >= 26 * 64
        ).items():
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewarptest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
