"""Roselite. Controlled refits for the ten-player trade forecast.
Static, kit and aim compare against blind with no derived pressure.
Other ablations compare with joint. Name score includes no reply.
"""

import numpy as np
import pandas as pd
from roselitetest16 import FILE as TEST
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
        for name in ("chain", "blind", "pair", "wrong", "silent", "sound", "static", "kit", "aim", "before", "after"):
            key = split + "_" + name
            if name != "chain" and key not in extra:
                continue
            p = (arms if name == "chain" else extra)[key].astype(float)
            r = p[:, 51:]
            q = r.sum(1)
            scores[name] = np.c_[
                (q - trade) ** 2,
                ((np.c_[1 - q, r] - np.eye(11)[label]) ** 2).sum(1),
                ((p[:, :51] - np.eye(51)[a]) ** 2).sum(1),
            ]
        for scope, i in scopes(z).items():
            for name in scores:
                if name == "chain":
                    continue
                ref = "blind" if name in ("static", "kit", "aim") else "chain"
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    name + "_vs_" + ref,
                    ["trade", "named", "opener"],
                    scores[name][i],
                    scores[ref][i],
                )
        print(split, {k: v.mean(0).round(6).tolist() for k, v in scores.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "roselitecontrol.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
