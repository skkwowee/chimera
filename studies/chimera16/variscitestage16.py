"""Variscite. Does predicting a quiet second for each player help?
Evaluate Split and Gate at the same damage deadlines, with and
without the early trigger offset. Primary follow-up Gate vs Split
clean ordered-pair Brier. Also diagnose the chance of a quiet first
second given a realized late first matchup. Never select alerts with
this post hoc information. All mass controls use the Meeting model.
"""

import numpy as np
import pandas as pd
from variscitegate16 import MAIN, TEST, path
from variscitescore16 import (
    OUT,
    REV,
    SPLITS,
    bootstrap,
    compare,
    contacts,
    development,
    load,
    read,
    scores,
    targets,
    unordered,
)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    recent, _ = contacts(z)
    rows = []
    for s in SPLITS:
        i, ref, _ = read(z, s, "meeting")
        pool = {}
        given = {}
        later = np.flatnonzero((t["phase"][i] == 1) | (t["phase"][i] == 2))
        x = t["edge"][i[later]]
        idx = np.where(x < 25, x, REV[x])
        clean = t["phase"][i[later]] == 2
        added = MAIN + (TEST if s == "strict" else ())
        for key in ("direct", "meeting", "race") + added:
            i, p, w = read(z, s, key, path) if key in added else read(z, s, key)
            pool[key] = scores(z, t, i, p, w, ref)
            active = unordered(p[later, 1].sum(-1))[np.arange(len(later)), idx]
            quiet = unordered(p[later, 2].sum(-1))[np.arange(len(later)), idx]
            given[key] = (quiet / (active + quiet).clip(1.0e-15) - clean) ** 2
        cases = [("gate", k) for k in ("split", "meeting", "direct", "race") + added[2:]] + [("split", "meeting")]
        if s == "strict":
            cases.append(("aux", "split"))
        compare(rows, d, z, t, i, s, pool, cases, recent)
        stat = bootstrap(d, z["r"][i[later]])
        for name, ref in cases:
            a = given[ref]
            b = given[name]
            rows.append(
                dict(
                    split=s,
                    scope="late",
                    model=name,
                    ref=ref,
                    task="status",
                    n=len(a),
                    base=a.mean(),
                    score=b.mean(),
                    **stat(a - b),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "variscitestage.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='clean'").to_string(index=False))


if __name__ == "__main__":
    main()
