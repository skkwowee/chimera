"""Xylia held development scoring. Average eligible slots per clock.

A player is outside when alive at impact and neither party in the
original damage event. Retain every clock. Null absorbs earlier and
absent cases in delayed scores. Log score here is for the full 21-way
forecast of first personal lethal contact, including early events.
Shoot first covers the next 32 ticks. After describes a first personal
gun kill followed by survival, other death or trade, with a null state.
Primary is strict outside late vs solo. All comparisons are paired
by clock, with 5000 fixed-forecast resamples of entire series. The
repeated tests and refits share data. No reserve scores.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from willowfinscore16 import grade, observed, outside
from willowfinscore16 import read as original
from xylianet16 import BANK, EARLY, FILE, MAIN, SPLITS, TEST, path


def read(t, s, key):
    if key == "original":
        return original(t, s, "branch")
    with np.load(path(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    q = p[:, :-1].reshape(len(p), 10, 54)
    return dict(
        gun=q[:, :, :21],
        hp=q[:, :, 21:42],
        turn=q[:, :, 42:45],
        after=q[:, :, 45:49],
        simple=q[:, :, 49:53],
        death=q[:, :, 53],
        win=p[:, -1],
    )


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    y = observed(t, b, h)
    r = t["r"]
    k = np.arange(len(r))
    ids = first(r, t["clock"], -k)
    scopes = [("all", k, bootstrap(d, r)), ("first", ids, bootstrap(d, r[ids]))]
    assert outside(t).any(1).all()
    rows = []
    for s in (*SPLITS, "clean"):
        p = read(t, s, "both")
        a = grade(t, y, p)
        for key in (*MAIN[1:], "original", "simple") + (TEST if s == "strict" else ()):
            other = dict(p, after=p["simple"]) if key == "simple" else read(t, s, key)
            v = grade(t, y, other)
            for scope, idx, stats in scopes:
                if scope == "first" and key in TEST:
                    continue
                for group, tasks in a.items():
                    if scope == "first" and group == "focus":
                        continue
                    for task, loss in tasks.items():
                        if key == "simple" and task not in ("after", "trade"):
                            continue
                        ref = v[group][task]
                        rec = dict(
                            split=s,
                            scope=scope,
                            group=group,
                            task=task,
                            ref=key,
                            n=len(idx),
                            score=loss[idx].mean(),
                            base=ref[idx].mean(),
                            **stats((ref - loss)[idx]),
                        )
                        rows.append(rec)
                        if group == "outside" and task == "late" and scope == "all":
                            print(s, key, *[round(rec[i], 7) for i in ("score", "base", "low", "high")], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "xyliascore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
