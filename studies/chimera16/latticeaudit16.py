"""Do new named alerts work better on the *same* pauses?

Evaluate both forecasters on the first threshold crossing selected
by either model alone, and on a model-neutral union policy. Cluster
the difference in correct top calls by series.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development
from latticebalance16 import dest
from leanwarn16 import first
from prismbalance16 import path
from prismmatch16 import read
from reticleevent16 import data
from strandgrid16 import grid


def main():
    z = read("strict")
    r = z["r"]
    d = development()[0].iloc[r]
    t = data()
    np.testing.assert_array_equal(t["r"], r)
    lead = np.minimum(*sides(t["hurt"])) / 64
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    with np.load(path("strict")) as a, np.load(dest("strict")) as b:
        for f in [a, b]:
            np.testing.assert_array_equal(r, f["r"])
        p = np.stack([a["prob"], b["prob"]])
    slot = p.argmax(2)
    conf = p.max(2)
    rows = []
    for scope, m, cut in [("all", r >= 0, 0.6), ("hidden", grid()["hidden"][r], 0.35)]:
        for rule, v in [("prior", conf[0]), ("entropy", conf[1]), ("union", conf.max(0))]:
            u = first(m & (v >= cut), rd, sec)
            k = slot[:, u]
            y = z["y"][u, k].astype(float)
            early = y * (lead[u, k] >= 1)
            w = np.ones(len(u)) / len(u)
            for metric, hit in [("correct", y), ("early", early)]:
                diff = hit[1] - hit[0]
                rows.append(
                    dict(
                        scope=scope,
                        rule=rule,
                        metric=metric,
                        n=len(u),
                        disagree=(k[0] != k[1]).sum(),
                        old=int(hit[0].sum()),
                        new=int(hit[1].sum()),
                        gain=w @ diff,
                        **compare(d.iloc[u], diff, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "latticeaudit.csv", index=False)
    print(
        df[["scope", "rule", "metric", "n", "disagree", "old", "new", "gain", "series_low", "series_high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
