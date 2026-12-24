"""Turns toward the fixed bomb bearing before and after the first tap and at close approaches."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    s = read("answer", store)
    o = read("tap", store)
    q = read("ray", store)
    i, g, j = [s[k] for k in ["i", "g", "j"]]
    actual = o["actual"][i]
    clear = q["wall0"][i, g, j] & ~q["smoke0"][i, g, j]
    quiet = ~o["cue"][i, 17:33, j, :2].any((1, 2))
    err = s["error"]
    eligible = (err[:, 32] >= 20) & (err[:, 32] <= 135)
    print("off", sum(actual & eligible), "blocked", sum(actual & eligible & ~clear))
    for lag in [8, 16, 32, 64]:

        def turn(error, lag=lag):
            ok = s["live"][:, 33 : 33 + lag] & s["defender"][:, 33 : 33 + lag]
            return (ok & (error[:, 33 : 33 + lag] <= error[:, 32, None] - 10)).any(1)

        aligned = (s["live"][:, 33 : 33 + lag] & (err[:, 33 : 33 + lag] <= 10)).any(1)
        now = turn(err)
        st = 32 - min(lag, 32)
        before = (err[:, st + 1 : 33] <= err[:, st, None] - 10).any(1)
        wrong = turn(s["wrong"])
        for name, mask in dict(
            tap=actual, close=~actual, blocked=actual & ~clear, quiet=actual & ~clear & quiet, approach=~actual & ~clear
        ).items():
            mask = mask & eligible
            if len(np.unique(s["r"][mask])) < 8:
                continue
            other = (s["wrong"][:, 32] >= 20) & (s["wrong"][:, 32] <= 135)
            val = {
                tag: v.astype(float)[:, None]
                for tag, v in dict(turn=now, reverse=wrong, prior=before, aligned=aligned).items()
            }
            tests = [("turn", "aligned")]
            if lag <= 32:
                tests.append(("turn", "prior"))
            compare(rows, d, s["r"], mask, lag, name, "observed", val, tests, ["rate"])
            if len(np.unique(s["r"][mask & other])) >= 8:
                compare(rows, d, s["r"], mask & other, lag, name, "observed", val, [("turn", "reverse")], ["rate"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftorient.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
