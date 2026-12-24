"""Event decomposition at 15 degrees, with opportunity and visibility strata."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("leave", store)
    g = read("guard", store)
    i = s["i"]
    masks = dict(
        all=i >= 0,
        prior=s["prior"],
        alone=~s["prior"],
        cue=s["cue"].any(1),
        visible=s["visible"],
        hidden=~s["visible"],
        multi=count[i, 1 - s["j"] // 5] > 1,
    )
    for k, _, _ in folds(b, src):
        for task, y in dict(gap=s["gap"], fresh=s["fresh"], depart=s["leave"] <= 64, harm=s["hit"] <= 128).items():
            tags = ["team", "current", "full"]
            tests = [("current", "team"), ("full", "current")]
            if task in ("gap", "fresh"):
                tags += ["stale", "wrong", "actor"]
                tests += [("current", "stale"), ("current", "wrong"), ("team", "actor")]
            err = {tag: ((g[k + tag + task] - y) ** 2)[:, None] for tag in tags}
            for scope, m in masks.items():
                compare(rows, d, r[i], m, 0, scope, k[:-1], err, tests, [task])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevanehold.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
