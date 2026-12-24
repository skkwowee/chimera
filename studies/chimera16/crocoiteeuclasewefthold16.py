"""Same held-out first defuses for attacker, commitment and win forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    o = read("tap", store)
    s = read("answer", store)
    z = read("probe", store)
    i = s["i"]
    ix = z["actual"]
    many = (o["x"][:, 32, 5:, 0] > 0).sum(1) > 1
    for k, _, _ in folds(b, src):
        tags = ["base", "aim", "stale", "wrong", "cover", "swap", "cue", "fake"]
        tests = [("aim", tag) for tag in tags if tag != "aim"] + [("cover", "swap"), ("cue", "fake")]
        err = {tag: np.column_stack([(z[k + tag + t] - z[t]) ** 2 for t in ["fire", "align"]]) for tag in tags}
        for scope, mask in dict(
            tap=o["actual"][i], approach=~o["actual"][i], off=o["actual"][i] & (s["error"][:, 32] >= 20)
        ).items():
            compare(rows, d, s["r"], mask, 0, scope, k[:-1], err, tests, ["fire", "align"])
        team = {
            tag: np.column_stack(
                [(z[k + tag + t] - z["win" if t == "mix" else t]) ** 2 for t in ["hold", "win", "mix"]]
            )
            for tag in tags
        }
        for scope, mask in dict(tap=ix >= 0, multi=many[ix]).items():
            compare(rows, d, o["r"][ix], mask, 0, scope, k[:-1], team, tests, ["hold", "win", "mix"])
            comp = {tag: team[tag][:, 2:3] for tag in tags}
            comp["direct"] = team["aim"][:, 1:2]
            compare(
                rows,
                d,
                o["r"][ix],
                mask,
                0,
                scope,
                k[:-1],
                comp,
                [("aim", "direct"), ("cover", "direct")],
                ["integrate"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewefthold.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
