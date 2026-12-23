"""Score clean opportunities with ineligible pairs zeroed at inference."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclaseboots16 import EARLY
from crocoiteeuclasenet16 import FILE, NET, OUT, development, sample


def group(p, index):
    return (p[:, :, None] * (index[:, :, None] == np.arange(10))).sum(1)


def models(a, b, split, goal):
    key = split + "_"
    valid = a["safe"] if goal == "fresh" else a["clean"]
    pp = {k[len(key) :]: a[k][:, :, 1].astype(float) for k in a.files if k.startswith(key)}
    if goal == "fresh":
        pp = {"event": pp["fresh"]}
    else:
        del pp["fresh"]
    pp["early_model"] = b[key + "long"][:, :, 1]
    pp["general"] = b[key + "long"].sum(2)
    return {k: p * valid for k, p in pp.items()}


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(EARLY) as b, np.load(NET) as f:
        s = a["s"]
        for h in (b, f):
            np.testing.assert_array_equal(h["s"], s)
        u = f["u"].reshape(-1, 40)
        v = f["v"].reshape(-1, 40)
        groups = units(
            dict(r=z["r"][s]), np.arange(len(s)), dict(all=s >= 0, no_ray=~f["visible"].reshape(-1, 40).any(1))
        )
        for split in ("strict", "teams", "maps"):
            for goal in ("fresh", "clear"):
                pp = models(a, b, split, goal)
                y = a[goal]

                def loss(p, y=y):
                    e = p - y
                    return np.c_[
                        (e**2).sum(1),
                        e.sum(1) ** 2,
                        (group(e, u) ** 2).sum(1),
                        (group(e, v) ** 2).sum(1),
                        1 - y[np.arange(len(y)), p.argmax(1)],
                    ]

                score(
                    rows,
                    d,
                    groups,
                    split,
                    goal,
                    {k: loss(p) for k, p in pp.items()},
                    ["pair", "any", "killer", "victim", "miss"],
                    "event",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
