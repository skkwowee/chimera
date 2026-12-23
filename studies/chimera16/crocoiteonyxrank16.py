"""How often does ranking beat proximity, line and random selection?
These scores are conditional on a later teammate covering the point."""

import numpy as np
import pandas as pd
from crocoiteonyxaudit16 import FILE, OUT, OWNER, best, development, sample, score, units
from crocoiteonyxnet16 import GRID, RAY, eye


def simple(z, a, b, r):
    i = a["i"]
    u = a["u"]
    q, w = a["q"][i], a["w"][i]
    x = z["x"][a["s"][q], 8, u]
    gap = np.linalg.norm(eye(x) - b["lane"][i], axis=1)
    near = np.exp(-gap / 500)
    line = r["line"][:, 0][q, w, u]
    angle = r["angle"][:, 0][q, w, u]
    return dict(nearest=near, clear=near + line, aim=near + line * 2 + angle, ready=near + a["ready"])


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OWNER) as b, np.load(RAY) as r, np.load(GRID) as grid:
        for f in (r, b, grid):
            np.testing.assert_array_equal(f["s"], a["s"])
        i = a["i"]
        q, w = a["q"], a["w"]
        truth = a["y"][:, 3]
        count = np.bincount(i, weights=truth)
        take = count > 0
        alive = grid["survive"][q, 2, w]
        groups = units(
            dict(r=z["r"][a["s"]]),
            q,
            dict(
                all=take,
                fresh=take & ~a["backup"],
                surviving=take & alive,
                shift=take & (b["y"][:, 6] > 0),
                unique=count == 1,
            ),
        )
        controls = simple(z, a, b, r)
        for split in ("strict", "teams", "maps"):
            ranks = dict(controls)
            for mode in ("full", "solo", "wrong", "mute", "still"):
                ranks[mode] = a[split + "_" + mode][:, 3]
            costs = {k: (1 - truth[best(p, i)])[:, None] for k, p in ranks.items()}
            costs["random"] = (1 - count / np.bincount(i))[:, None]
            score(rows, d, groups, split, "conditional", costs, ["miss"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
