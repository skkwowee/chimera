"""Replicate with fresh seeds, control width, and test if order matters."""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, setup, updated
from crocoiterelaychain16 import FILE as PREV
from crocoiterelaytrack16 import FILE, development, g, sample, targets


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    state = targets(z)
    code = state.argmax(1).clip(0, 2)
    margin = MARGIN[deaths(z)]
    rows = []
    with np.load(FILE) as f, np.load(PREV) as prev, np.load(LAW) as h:
        for k in b:
            for bank in (f, h, prev):
                np.testing.assert_array_equal(bank[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            all_players = (h[split + "_full"][:, :11] * cost).sum(1)
            v = branch(x, y, sign, code, 3, cv)
            err = {}
            for key in ["previous"] + [k.removeprefix(split + "_") for k in f.files if k.startswith(split + "_")]:
                p = prev[split + "_full"] if key == "previous" else f[split + "_" + key]
                pr = p[:, -10:].sum(1)
                err[key] = np.c_[(pr - (code == 2)) ** 2, ((p[:, -10:] - state[:, 2:]) ** 2).sum(1)]
                if key != "direct":
                    pred = (np.c_[p[:, :2], pr] * v).sum(1)
                    err[key] = np.c_[err[key], (pred - y) ** 2, ((pred + all_players) / 2 - y) ** 2]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    n = v.shape[1]
                    if k != "track":
                        g.summarize(
                            rows,
                            meta,
                            "history",
                            split,
                            scope,
                            k + "_vs_track",
                            ["trade", "identity", "price", "blend"][:n],
                            v,
                            a["track"][:, :n],
                        )
                for k, w in (("base", direct), ("half", (direct + all_players) / 2)):
                    g.summarize(
                        rows,
                        meta,
                        "history",
                        split,
                        scope,
                        k + "_vs_track",
                        ["blend"],
                        reduce(((w - y) ** 2)[:, None]),
                        a["track"][:, [-1]],
                    )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelaycheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
