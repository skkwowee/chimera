"""Within-round paired shifts for the same T and CT. Flag overlapping observation windows."""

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
    i, g, j = [s[k] for k in ["i", "g", "j"]]
    actual = o["actual"][i]
    tick = o["tick"][i]
    key = s["r"] * 100 + g * 10 + j
    lookup = {key[a]: a for a in np.flatnonzero(~actual)}
    tap = np.array([a for a in np.flatnonzero(actual) if key[a] in lookup])
    earlier = np.array([lookup[key[a]] for a in tap])
    gap = tick[tap] - tick[earlier]
    assert (gap > 0).all()
    err = s["error"]
    print(len(tap), np.median(gap))
    for lag in [8, 16, 32]:
        valid = s["live"][:, 33 : 33 + lag] & s["defender"][:, 33 : 33 + lag]
        turned = ((err[:, 33 : 33 + lag] <= err[:, 32, None] - 10) & valid).any(1)
        aligned = ((err[:, 33 : 33 + lag] <= 10) & valid).any(1)
        signals = np.c_[turned, aligned, s["fire"] <= lag].astype(float)
        for scope, mask in dict(
            all=gap > 0, separate=gap > lag, off=(gap > lag) & (err[tap, 32] >= 20) & (err[earlier, 32] >= 20)
        ).items():
            if len(np.unique(s["r"][tap][mask])) < 8:
                continue
            compare(
                rows,
                d,
                s["r"][tap],
                mask,
                lag,
                scope,
                "observed",
                dict(tap=signals[tap], approach=signals[earlier]),
                [("tap", "approach")],
                ["turn", "align", "fire"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweftpaired.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
