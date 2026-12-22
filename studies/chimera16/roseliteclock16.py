"""Roselite. Timing ablations against the original linked trade forecast."""

import numpy as np
import pandas as pd
from roselitetime16 import FILE as TEST
from roselitetrade16 import FILE, development, g, m, read, scopes, targets


def main():
    z, _, arms = read(FILE)
    with np.load(TEST) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        extra = dict(f)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    a, _, trade, who, *_ = targets(z)
    label = np.where(trade, who + 1, 0)
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        scores = {}
        for name in ("chain", "shared", "16", "32", "64", "swap"):
            key = split + "_" + ("32" if name == "swap" else name)
            if name != "chain" and key not in extra:
                continue
            if name == "chain":
                r = arms[key][:, 51:]
            elif name == "swap":
                r = extra[key][:, 10:]
            else:
                r = extra[key][:, :10]
            r = r.astype(float)
            q = r.sum(1)
            scores[name] = np.c_[(q - trade) ** 2, ((np.c_[1 - q, r] - np.eye(11)[label]) ** 2).sum(1)]
        for scope, i in scopes(z).items():
            for a, b in [("chain", "16"), ("chain", "32"), ("chain", "64"), ("shared", "32"), ("swap", "32")]:
                if b not in scores:
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    a + "_vs_" + b,
                    ["trade", "named"],
                    scores[a][i],
                    scores[b][i],
                )
        print(split, {k: v.mean(0).round(6).tolist() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "roseliteclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
