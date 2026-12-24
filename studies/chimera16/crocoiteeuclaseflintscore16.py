"""Evaluate exposure and damage forecasts at the original read, clustered by series."""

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

    m = read("model", store)
    e = read("events", store)
    p = read("probe", store)
    idx = m["idx"]
    i = p["i"][idx]
    shot = n["cue"].any(1)[i, p["h"][idx], 0]
    step = n["cue"].any(1)[i, p["h"][idx], 1]
    masks = dict(
        all=i >= 0,
        step=step & ~shot,
        shot=shot,
        smoke=p["smoke"][idx],
        clean=~p["smoke"][idx],
        equal=count[i, 0] == count[i, 1],
        motion=p["kin"][idx, 8] > 0.2,
    )
    for k, _, _ in folds(b, src):
        for endpoint, y in dict(open=e["exposure"] <= 64, hit=e["hit"] <= 128, early=e["exposure"] <= 16).items():
            tags = ["base", "kin", "room", "both", "all"]
            if endpoint != "early":
                tags += ["back", "lag", "swap", "actor", "enemy"]
            vals = {tag: ((m[k + tag + endpoint] - y) ** 2)[:, None] for tag in tags}
            tests = [("both", tag) for tag in tags if tag != "both"] + [
                ("all", "room"),
                ("room", "kin"),
                ("kin", "base"),
            ]
            for scope, mask in masks.items():
                compare(rows, d, r[i], mask, 0, scope, k[:-1], vals, tests, [endpoint])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
