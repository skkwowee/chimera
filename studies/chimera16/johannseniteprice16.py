"""Johannsenite. Price a kill and a death with stronger roster controls.

One-second death and kill marginals are multiplied at inference.
Half blends mix that price with the direct team win forecast. Strict,
teams and maps are development refits. Series intervals are exploratory.
"""

import numpy as np
import pandas as pd
from johannsenitegear16 import FILE as EXTRA
from johannsenitenet16 import FILE, development, e, g, m
from johannsenitescore16 import price


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(EXTRA) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(z[key], f[key])
        z.update(dict(f))
    r = z["r"]
    d = development()[0]
    frame = d.iloc[r].reset_index(drop=True)
    first = e.first_crossing(z, np.ones(len(r)), 0)
    rows = []
    rich = dict(z, core=np.c_[z["core"], z["margin"]])
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        base, _ = price(z, cv)
        linear, law = price(rich, cv)
        arms = {k: z[split + "_" + k] for k in ("compact", "rich", "team")}
        arms.update(base=base, linear=linear, direct=z[split + "_direct"][:, -1])
        for tag in ("named", "support", "blind"):
            k, v = (1 - z[split + "_" + tag][:, [14, 21]].astype(float)).T
            arms[tag] = (law * np.c_[(1 - k) * (1 - v), k * (1 - v), (1 - k) * v, k * v]).sum(1)
        arms["half"] = (arms["team"] + arms["support"]) / 2
        for scope, i in (("all", np.arange(len(r))), ("first", first), ("after", np.flatnonzero(z["first"]))):
            for a, b in (
                ("base", "linear"),
                ("linear", "compact"),
                ("compact", "rich"),
                ("direct", "rich"),
                ("rich", "team"),
                ("compact", "team"),
                ("linear", "support"),
                ("blind", "named"),
                ("named", "support"),
                ("team", "support"),
                ("team", "half"),
            ):
                errors = [(arms[key][i, None] - z["win"][i, None]) ** 2 for key in (a, b)]
                g.summarize(rows, frame.iloc[i], "brier", split, scope, a + "_vs_" + b, ["win"], *errors)
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "johannseniteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
