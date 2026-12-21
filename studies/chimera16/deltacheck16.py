"""Stratify held win gains by information already known at injury.

Each scope weights series, rounds then injuries equally within scope.
Pointwise uncertainty holds forecasts fixed. Repeated episodes and
overlapping subgroups preclude independent or causal interpretation.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltarisk16 import SPLITS
from deltavalue16 import path
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights


def main():
    d = development()[0]
    z = read()
    r = z["r"]
    index = pd.MultiIndex.from_arrays([r, z["tick"], z["j"]])
    assert index.is_unique
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            m = dict(f)
        use = np.isin(r, m["r"])
        np.testing.assert_array_equal(r[use], m["r"])
        np.testing.assert_array_equal(z["tick"][use], m["tick"])
        live = z["live"][use]
        victim = live[np.arange(len(live)), z["j"][use]]
        count = live.reshape(-1, 2, 5).sum(2)
        level = count[:, 0] == count[:, 1]
        firstcase = np.zeros(len(live), bool)
        firstcase[first(count[:, 0] > 0, m["r"], m["tick"])] = True
        wall = z["wall"][use, 1] & ~z["screen"][use, 1]
        away = live & (np.arange(10) != z["i"][use, None]) & (np.arange(10) != z["j"][use, None])
        cross = (wall & away[:, :, None] & away[:, None, :]).any((1, 2))
        for scope, mask in dict(
            first=firstcase,
            later=~firstcase,
            live=victim,
            lost=~victim,
            level=level,
            unequal=~level,
            other=cross,
            isolated=~cross,
            level_live=level & victim,
        ).items():
            sub = d.iloc[r[use][mask]]
            y = sub.win.to_numpy(float)
            w = weights(sub)
            base = m["base"][mask]
            direct = m["direct"][mask]
            v = (base - y) ** 2 - (direct - y) ** 2
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    n=len(y),
                    rounds=len(np.unique(r[use][mask])),
                    observed=w @ y,
                    forecast=w @ direct,
                    base=w @ (base - y) ** 2,
                    score=w @ (direct - y) ** 2,
                    gain=w @ v,
                    **compare(sub, v, w),
                )
            )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "deltacheck.csv", index=False, float_format="%.9f")
    print(
        tab.loc[tab.split == "strict", ["scope", "n", "rounds", "base", "score", "gain", "series_low", "series_high"]]
    )


if __name__ == "__main__":
    main()
