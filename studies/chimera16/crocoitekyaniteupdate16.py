"""Center tactical updates on training-only state expectations.
Use probability changes from conditional outcome tables."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekyaniteprice16 import FILE, NET, board, context, development, g, m, sample
from crocoitekyanitereact16 import FILE as REACT


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(FILE) as b, np.load(REACT) as c:
        s = a["s"]
        for f in (b, c):
            np.testing.assert_array_equal(s, f["s"])
        x = context(z, d, 32, s)[1]
        u = a["u"].reshape(-1, 40)
        target = board(a["target"], u)
        y = b["y"]
        groups = units(dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            expected = np.zeros_like(target, dtype=float)
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                xx, st = m.transform(x, train)
                xt = st(x[test])
                p = np.stack([m.expit(xt @ m.logistic(xx, t, penalty=120)) for t in target[train].T], 1)
                expected[test] = p / p.sum(1, keepdims=True)
            price = b[key + "prices"]
            forecasts = dict(
                projection=a[key + "mute"],
                static=a[key + "base"],
                cue=c[key + "event"],
                products=c[key + "both"],
                wrong=a[key + "wrong"],
                full=a[key + "full"],
            )
            shifts = {k: ((board(p, u) - expected) * price).sum(1) for k, p in forecasts.items()}
            shifts["half"] = shifts["cue"] / 2
            shifts["reverse"] = -shifts["cue"]
            shifts["motion"] = shifts["projection"] - shifts["static"]
            shifts["same"] = 0
            for kind in ("combat", "calibrated", "direct"):
                base = b[key + kind]
                costs = {k: ((base + v).clip(0, 1) - y)[:, None] ** 2 for k, v in shifts.items()}
                score(rows, d, groups, split, kind, costs, ["win"], "same")
    pd.DataFrame(rows).to_csv(OUT / "crocoitekyaniteupdate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
