"""Exposure-to-damage bridge versus the same direct forecasts."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    e = read("events", store)
    m = read("model", store)
    val = read("convert", store)
    p = read("probe", store)
    i = p["i"][m["idx"]]
    y = e["hit"] <= 128
    for k, _, _ in folds(b, src):
        z = {tag: val[k + tag] for tag in ["bothboth", "roomboth", "roomroom", "bothroom"]}
        z.update(
            direct=m[k + "bothhit"], simple=m[k + "roomhit"], shift=m[k + "roomhit"] + z["roomboth"] - z["roomroom"]
        )
        err = {tag: ((q.clip(0, 1) - y) ** 2)[:, None] for tag, q in z.items()}
        tests = [
            ("bothboth", "direct"),
            ("roomboth", "direct"),
            ("roomboth", "roomroom"),
            ("shift", "simple"),
            ("shift", "direct"),
        ]
        for scope, mask in dict(all=i >= 0, clean=~p["smoke"][m["idx"]], equal=count[i, 0] == count[i, 1]).items():
            compare(rows, d, r[i], mask, 0, scope, k[:-1], err, tests, ["hit"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
