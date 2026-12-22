"""Tupelo. Which rounds receive a different forecast?

Exploratory strict first pause per round at which the context win
probability differs from the roster by at least ten percentage points.
Both forecasts are made at tick +16. Report mutually exclusive upward
and downward groups, and side flips. No future outcomes enter selection.
Use Salal Motion and Tupelo's three response bins as supplemental
references for the two-bin body-width retest on all development fits.
"""

import numpy as np
import pandas as pd
import salalplus16
import tupeloplus16
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalscore16 import read as baseline
from tupeloscore16 import FILE, SPLITS, laws, name, read, summed


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    r = t["r"]
    y = t["won"]
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"tupelovalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            roster = f["roster"]
            value = f["direct"]
            ready = f["ready"]
        delta = value - roster
        ids = np.flatnonzero(ready & (np.abs(delta) >= 0.1))
        ix = ids[first(r[ids], t["clock"][ids], np.abs(delta[ids]))]
        for label, v in dict(
            large=ix, up=ix[delta[ix] > 0], down=ix[delta[ix] < 0], flip=ix[(roster[ix] > 0.5) != (value[ix] > 0.5)]
        ).items():
            stats = bootstrap(d, r[v])
            rows.append(
                dict(
                    split=s,
                    target="win",
                    scope=label,
                    model="context",
                    ref="roster",
                    n=len(v),
                    eligible=len(np.unique(r[ready])),
                    pred=value[v].mean(),
                    prior=roster[v].mean(),
                    actual=y[v].mean(),
                    wins=y[v].sum(),
                    base=((roster[v] - y[v]) ** 2).mean(),
                    score=((value[v] - y[v]) ** 2).mean(),
                    **stats((roster[v] - y[v]) ** 2 - (value[v] - y[v]) ** 2),
                )
            )
            if s == "strict" and label in ("up", "down"):
                for u in v[np.argsort(-np.abs(delta[v]))[:2]]:
                    row = d.iloc[r[u]]
                    print(
                        label,
                        u,
                        row.pair,
                        row["map"],
                        row["round"],
                        t["context"][u, 1] * 90 + 0.25,
                        t["j"][u],
                        t["i"][u],
                        roster[u],
                        value[u],
                        y[u],
                        t["first"][u],
                        t["dead"][u],
                        t["taken"][u],
                    )
        law = laws(read(t, s, "body"))
        p = {"three": (law["named"], law["trade"], law["win"])}
        for k in ("motion", *tupeloplus16.MAIN):
            a = baseline(t, s, k, salalplus16 if k == "motion" else tupeloplus16)
            p[k] = (a[:, :6], a[:, 15], a[:, 16])
        stats = bootstrap(d, r)
        for j, (target, truth) in enumerate([("named", name(t, 33)), ("trade", t["outcome"] == 3), ("win", y)]):
            loss = {k: summed(truth, v[j]) if j == 0 else (v[j] - truth) ** 2 for k, v in p.items()}
            for model, ref in [
                ("body", "center"),
                ("body", "motion"),
                ("local", "body"),
                ("local", "three"),
                ("body", "three"),
            ]:
                rows.append(
                    dict(
                        split=s,
                        target=target,
                        scope="all",
                        model=model,
                        ref=ref,
                        n=len(r),
                        base=loss[ref].mean(),
                        score=loss[model].mean(),
                        **stats(loss[ref] - loss[model]),
                    )
                )
    df = pd.DataFrame(rows)
    print(df[df.split == "strict"].to_string(index=False))
    df.to_csv(OUT / "tupeloshift.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
