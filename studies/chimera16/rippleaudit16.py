"""Assess the two-fight forecast with nonoverlap and different weights.
Score only one preselected clock per round, or a greedy nonoverlap
sequence. The interval is conditional on development predictions.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from leanwarn16 import first
from pressmatch16 import compare
from ripplegrid16 import read
from ripplejoint16 import fetch


def main():
    d = development()[0]
    t = read()
    tab = fetch("strict", t)
    r = t["r"]
    tick = t["tick"]
    target = t["win"]
    frame = d.iloc[r]
    round_start = np.zeros(len(r), bool)
    round_start[first(r >= 0, r, tick)] = True
    nonoverlap = np.zeros(len(r), bool)
    for ix in pd.Series(r).groupby(r).indices.values():
        last = -999
        for p in ix:
            if tick[p] > last + 192:
                nonoverlap[p] = True
                last = tick[p]
    assert np.all(nonoverlap[round_start])
    series = frame.series.to_numpy()
    n = len(load_forecasts()[0])
    grid = tab["grid"]
    p = tab["pair"]
    q = tab["away"]
    v = np.einsum("np,nq,npq->n", p, q, grid)
    np.testing.assert_allclose(v, tab["both"])
    scopes = dict(
        first=round_start,
        spaced=nonoverlap,
        round=r >= 0,
        series=r >= 0,
        core=r < n,
        extra=r >= n,
        early=tick - t["start"] < 40 * 64,
        late=tick - t["start"] >= 80 * 64,
        many=t["count"].min(1) >= 4,
        close=abs(t["count"][:, 0] - t["count"][:, 1]) <= 1,
    )
    rows = []
    for name, m in scopes.items():
        w = np.ones(m.sum())
        if name in ["round", "series"]:
            w /= pd.Series(r[m]).groupby(r[m]).transform("size").to_numpy()
        if name == "series":
            w /= pd.Series(w).groupby(series[m]).transform("sum").to_numpy()
        w /= w.sum()
        for ref in ["direct", "lighter", "focal", "elsewhere"]:
            row = compare(frame.iloc[m], target[m], tab[ref][m], v[m], w)
            rows.append(
                dict(scope=name, ref=ref, observed=w @ target[m], expected=w @ v[m], rounds=len(np.unique(r[m])), **row)
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rippleaudit.csv", index=False)
    print(
        df[df.ref == "direct"][["scope", "n", "rounds", "base", "brier", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
