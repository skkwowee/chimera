"""Does updating change forecasts of the same future players?
Include casualties already observed as fixed at probability one."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import m
from crocoiteflashvalue16 import clocks, score, units
from crocoitestrideend16 import FILE, development, g, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        s, h, q, u, y = [f[k] for k in ("s", "h", "q", "u", "y")]
        b, r, masks = clocks(z, s, h)
        plan = units(b, r, {k: masks[k] for k in ("all", "later", "last")})
        start = np.searchsorted(s, s)
        duel = (np.arange(10) == z["i"][s, None]) | (np.arange(10) == z["j"][s, None])
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def build(v):
            p = np.ones((len(s), 10))
            p[q, u] = v
            return p

        actual = build(y[:, 0])
        np.testing.assert_array_equal(actual, actual[start])

        def error(v):
            e = v - actual
            return np.c_[(e**2).mean(1), ((e**2) * duel).sum(1) / 2, ((e**2) * ~duel).sum(1) / 8, (e @ sign) ** 2]

        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): build(f[k][:, 0]) for k in f.files if k.startswith(split + "_")}
            full = bank["full"]
            bank["frozen"] = full[start]
            bank["known"] = build(full[start][q, u])
            bank["duel"] = np.where(duel, full, bank["known"])
            bank["outside"] = np.where(~duel, full, bank["known"])
            bank["half"] = (bank["known"] + full) / 2
            score(
                rows,
                d,
                plan,
                split,
                "fixed",
                {k: error(p) for k, p in bank.items()},
                ["player", "duel", "outside", "margin"],
                "full",
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestrideaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
