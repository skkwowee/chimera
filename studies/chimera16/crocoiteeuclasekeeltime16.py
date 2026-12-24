"""Compare T victory estimates on the identical post-kill sample."""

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
    z = read("clock", store)
    many = a["live"][:, 5:].sum(1) > 1
    late = a["age"] >= 26 * 64
    groups = dict(
        all=a["i"] >= 0, late=late, early=~late, no_attempt=~a["prior"], many=many, kit=many & a["kit"].any(1)
    )
    tags = ["base", "core", "route", "line", "wrong", "none", "static", "short", "stale", "holder"]
    for k, _, _ in folds(b, src):
        err = {tag + str(p): ((z[k + tag + str(p)] - z["y"]) ** 2)[:, None] for tag in tags for p in [8, 35, 100]}
        err["loom"] = ((z[k + "loom"] - z["y"]) ** 2)[:, None]
        tests = (
            [
                ("route35", tag)
                for tag in err
                if tag != "route35" and (tag.endswith("35") or tag in ["loom", "route8", "route100"])
            ]
            + [("route8", tag + "8") for tag in tags if tag != "route"]
            + [("route8", "loom")]
        )
        for scope, mask in groups.items():
            compare(rows, d, a["r"], mask, 0, scope, k[:-1], err, tests, ["victory"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeeltime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
