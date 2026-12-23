"""Separate turning before any sampled line from turning after one.
Keep all matched pairs for joint outcomes. Retrospective restrictions
using future exposure or further shots are descriptive only."""

import numpy as np
import pandas as pd
from crocoiteonairnet16 import FILE
from crocoiteonairpair16 import OUT, at, degrees, development, events, sample, score, units


def main():
    d = development()[0]
    z = sample()
    with np.load(FILE) as f:
        a, u, i, c = [f[k] for k in ("a", "u", "i", "c")]
        clean = f["clean"] & f["solo"]
    ids, r = np.unique(z["r"][a], return_inverse=True)
    end = np.minimum(z["remaining"][a], z["plant"][a] - z["t"][a] - 1)
    count = events(z)
    rows = []
    x = at(z, 0)[a]
    obs = np.arange(len(a))
    initial = degrees(x)[obs, u]
    dist = np.linalg.norm(x[obs, i, :3] - x[obs, u, :3], axis=1)
    more = count("shot", 0, 32)[a, i] > 0
    screen = z["veil"][a, 3, u, i]
    team = z["view"][a, 3, :, i].any(1)

    def turned(h):
        y = x.copy()
        y[:, :, 3:5] = at(z, h)[a, :, 3:5]
        return ((initial - degrees(y)[obs, u]) >= 12) & ((end >= h) & (at(z, h)[a, u, 5] > 0))[:, None]

    early = turned(16)
    for h in (24, 32):
        t = turned(h)
        visible = z["view"][a, 4 : np.searchsorted(z["hs"], h) + 1, u, :].any(1)
        both = ~visible[obs, i] & ~visible[obs, c]
        unhurt = count("take", 0, h)[a, u] == 0
        active = (at(z, h)[a, i, 5] > 0) & (at(z, h)[a, c, 5] > 0) & (at(z, h)[a, u, 5] > 0) & (end >= h)

        def out(j, t=t, visible=visible, both=both, unhurt=unhurt):
            yes = t[obs, j]
            return np.c_[yes, yes & both, yes & both & unhurt, yes & ~early[obs, j], visible[obs, j]].astype(float)

        scopes = dict(
            all=a >= 0,
            isolated=clean,
            near=dist <= 800,
            far=dist > 800,
            smoke=screen,
            wall=~screen,
            unshared=~team,
            shared=team,
            retained=active & both & unhurt,
            persistent=more,
            single=~more,
        )
        plan = units(dict(r=ids), r, scopes)
        score(
            rows,
            d,
            plan,
            "observed",
            "at" + str(h),
            dict(shooter=out(i), other=out(c)),
            ["turn", "screened", "safe", "new", "line"],
            "other",
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonairhide.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
