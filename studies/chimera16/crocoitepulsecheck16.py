"""Fresh-seed current aim controls. Compare round blending, warning
lead for victim death and forecast calibration at first crossing.
"""

import numpy as np
import pandas as pd
from crocoitepulselaw16 import FILE as FULL
from crocoitepulselean16 import FILE, development, g, outcomes, sample
from crocoitepulseprice16 import BITS, MARGIN, m, price, setup, updated
from crocoitepulsescore16 import e, timing


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    code = outcomes(z)
    q = np.arange(len(code))
    obs = np.eye(11)[MARGIN[code].astype(int) + 5]
    dead = BITS[code]
    duel = (dead[q, b["i"]] == 0) & (dead[q, b["j"]] > 0)
    lead = timing(z)[1][use] - 16
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    rows = []
    with np.load(FILE) as f, np.load(FULL) as old:
        for key in b:
            for bank in (f, old):
                np.testing.assert_array_equal(b[key], bank[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, MARGIN[code], cv)
            err = {}
            for k in [split + "_full"] + f.files:
                if not k.startswith(split + "_"):
                    continue
                v = (old if k.endswith("_full") else f)[k]
                p = v[:, :11]
                pred = (p * cost).sum(1)
                name = k.removeprefix(split + "_")
                err[name] = np.c_[
                    v[:, -1],
                    ((p - obs) ** 2).sum(1),
                    (v[:, 21] - duel) ** 2,
                    (pred - y) ** 2,
                    ((pred + direct) / 2 - y) ** 2,
                ]
                if name in ("lean", "full"):
                    for cut in (0.5, 0.6, 0.7):
                        sel = e.first_crossing(b, v[:, 21], cut)
                        if not len(sel):
                            continue
                        good = sel[duel[sel]]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=name,
                                cut=cut,
                                n=len(sel),
                                eligible=len(units["round"][0]),
                                hits=len(good),
                                useful=(lead[good] >= 16).sum(),
                                forecast=v[sel, 21].mean(),
                                observed=duel[sel].mean(),
                                lead=np.median(lead[good]) / 64 if len(good) else np.nan,
                            )
                        )
            names = ["joint", "margin", "duel", "mediated", "blend"]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    if k != "lean":
                        g.summarize(rows, meta, "check", split, scope, k + "_vs_lean", names, v, a["lean"])
                g.summarize(
                    rows,
                    meta,
                    "check",
                    split,
                    scope,
                    "direct_vs_lean",
                    names[-2:],
                    reduce(np.repeat(((direct - y) ** 2)[:, None], 2, axis=1)),
                    a["lean"][:, -2:],
                )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulsecheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
