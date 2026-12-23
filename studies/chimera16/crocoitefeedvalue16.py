"""Integrate postkill player survival risks on the exact Feed population."""

import numpy as np
import pandas as pd
from crocoiteescrowvalue16 import distribution
from crocoitefeedprice16 import (
    FILE,
    OUT,
    context,
    development,
    first,
    g,
    integrate,
    norm,
    pack,
    sample,
    score,
    snapshot,
    units,
)
from crocoitefeedten16 import FILE as TEN


def main():
    z = sample()
    d = development()[0]
    rows = []
    n = len(z["r"])
    with np.load(TEN) as f, np.load(FILE) as b:
        a = snapshot(b, 0)
        q, w, y = f["q"], f["w"], f["y"]
        s = np.unique(q)
        np.testing.assert_array_equal(s, np.unique(a["q"]))
        x, pressure, sign = context(z, d, 0, s)
        p = z["p"][s]
        win = d.win.to_numpy()[z["r"][s]].astype(float)
        dead = pack(f, y[:, 0], n)[s]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        idx = np.arange(len(s))
        init = np.zeros(len(s), bool)
        init[first(r, z["t"][s], s >= 0, s * 0)] = True
        opening = (z["x"][s, 3, :, 5] > 0).sum(1) == 10
        plan = units(dict(r=ids), r, dict(all=s >= 0, first=init, opening=init & opening))
        row = np.searchsorted(s, q)
        actor = units(
            dict(r=ids),
            r[row],
            dict(
                all=q >= 0,
                killer=w == p[row],
                allies=(w != p[row]) & (w // 5 == p[row] // 5),
                rivals=w // 5 != p[row] // 5,
            ),
        )
        kill = np.arange(10) == p[:, None]
        margin = dead @ np.where(np.arange(10) < 5, -1, 1) + 5
        truth = pack(a, a["y"][:, 0], n)[s].sum(1)
        print(len(s), truth.sum(), dead[idx, p].sum(), flush=True)
        assert (dead[idx, p] >= truth).all()
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k][:, 0].astype(float) for k in f.files if k.startswith(split + "_")}
            score(
                rows,
                d,
                actor,
                split,
                "player",
                {k: ((v - y[:, 0]) ** 2)[:, None] for k, v in bank.items()},
                ["dead"],
                "full",
            )
            risks = {k: pack(f, v, n)[s] for k, v in bank.items()}
            trade = norm(pack(a, a[split + "_full"][:, 0], n))[s].sum(1)
            risks["exact"] = np.where(kill, trade[:, None], risks["full"])
            risks["just"] = np.where(kill, risks["full"], risks["plain"])
            risks["others"] = np.where(kill, risks["plain"], risks["full"])
            cv = tr[:, s], te[:, s]
            for panel, mat in (("board", x), ("pressure", pressure)):
                direct, table = integrate(mat, win, cv, margin, 11)
                _, cost = integrate(mat, win, cv, (1 + sign * truth).astype(int), 3)
                only = cost[:, 1] * (1 - trade) + cost[idx, (1 + sign).astype(int)] * trade
                pred = {k: (distribution(v) * table).sum(1) for k, v in risks.items()}
                pred.update(raw=direct, trade=only, blend=(pred["full"] + direct) / 2)
                score(
                    rows,
                    d,
                    plan,
                    split,
                    panel,
                    {k: ((v - win) ** 2)[:, None] for k, v in pred.items()},
                    ["win"],
                    "full",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
