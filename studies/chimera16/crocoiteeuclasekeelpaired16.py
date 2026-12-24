"""Same outcome orientation and matched penalties for post-kill victory."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    q = read("control", store)
    a = read("access", store)
    s = read("clock", store)
    y = s["y"]
    groups = dict(
        all=y >= 0,
        no_attempt=~a["prior"],
        late=a["age"] >= 26 * 64,
        equal=a["live"][:, :5].sum(1) == a["live"][:, 5:].sum(1),
    )
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: ((v - y) ** 2)[:, None] for key, v in q.items() if key.startswith(k)}
        for tag in ["route", "base", "holder", "core"]:
            np.testing.assert_allclose(s[k + tag + "8"], q[k + tag + "8"])
        tests = (
            [("route8", tag) for tag in vals if tag != "route8"]
            + [(tag + str(p), "gap" + str(p)) for p in [1, 3, 8, 35, 70] for tag in ["holder", "base", "absolute"]]
            + [("gap8", "gap70"), ("route3", "gap3")]
        )
        for scope, mask in groups.items():
            compare(rows, d, a["r"], mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeelpaired.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
