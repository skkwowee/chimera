"""Compare direct side models and simultaneous lead transitions."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasejointcompact16 import FILE as DIRECT
from crocoiteeuclasejointcompact16 import development, sample
from crocoiteeuclasejointlaw16 import FILE, TEAM, events
from crocoiteeuclasejointmix16 import FILE as MIX
from crocoiteeuclasejointteam16 import NAMES


def models(a, b, c, split):
    key = split + "_"
    y = c["before"]
    p = c[key + "full"].astype(float)
    v = c[key + "repeat"].astype(float)
    r = events(b[key + "motion"].astype(float))
    other = events(a[key + "flip"].astype(float))
    return dict(
        motion=r,
        compact=p[:, :9],
        average=(p[:, :9] + v[:, :9]) / 2,
        flip=np.where(y, 1 - p[:, 10:], p[:, 10:]),
        still=c[key + "still"][:, :9],
        noaim=c[key + "noaim"][:, :9],
        blend=(p[:, :9] + r) / 2,
        actor=other,
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(MIX) as b, np.load(DIRECT) as c, np.load(TEAM) as t:
        np.testing.assert_array_equal(c["y"], t["y"])
        q = np.repeat(a["q"], 4)
        m = dict(r=z["r"][a["s"]])
        y = c["y"][:, :9]
        now = c["before"]
        groups = units(m, q, dict(all=q >= 0, trailing=~now[:, 2], leading=now[:, 2], contest=now[:, 4]))
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, c, split)
            costs = {k: (v - y) ** 2 for k, v in pp.items()}
            score(rows, d, groups, split, "side", costs, NAMES[:9], "motion")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
