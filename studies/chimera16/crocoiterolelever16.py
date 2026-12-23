"""Nonlinear manpower odds conditional on a two-second forecast.

Only pre-impact state and current damage enter the direct model.
Prices fit on realized training counts are integrated over all held
forecast counts. Allow the marginal value of another death to rise in
thin fights and measure extra value over an equally flexible direct fit.
"""

import numpy as np
import pandas as pd
from crocoiteonsetcover16 import plans
from crocoiterolenet16 import FILE, at
from crocoiterolevalue16 import CT, T, designs, g, load, m, price, slices


def pressure(nt, nc):
    return np.stack(
        [
            (nt - nc) / (nt + nc + 1),
            np.log((nt + 0.25) / (nc + 0.25)),
            (nt == 0) * -1.0 + (nc == 0),
            (nt == 1) * -1.0 + (nc == 1),
            (nt == 1) & (nc == 1),
        ],
        -1,
    )


def main():
    d, z, code = load()
    q = np.arange(len(code))
    y = d.win.to_numpy()[z["r"]].astype(float)
    x = designs(d, z)["surviving"]
    units = slices(z)
    alive = z["live"].copy()
    alive[q, z["j"]] = z["dmg"] < at(z, -1)[q, z["j"], 5]
    nt, nc = alive[:, :5].sum(1), alive[:, 5:].sum(1)
    total = nt + nc
    units["thin"] = plans(z, total <= 5)["round"]
    x2 = np.c_[x, pressure(nt, nc), nt - nc]
    bins = 6 * T + CT
    table = np.eye(36)[bins]
    t, c = np.divmod(np.arange(36), 6)
    up = z["live"][:, :5].sum(1)[:, None]
    down = z["live"][:, 5:].sum(1)[:, None]
    extra = pressure((up - t).clip(0), (down - c).clip(0))
    basis = np.concatenate([np.broadcast_to((c - t)[None, :, None], (*extra.shape[:2], 1)), extra], 2)
    rows = []
    with np.load(FILE) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[key], f[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            prob = f[split + "_still"] @ table
            cost, direct = price(x, y, (CT - T)[code], cv)
            ordinary = (prob * cost[:, 5 + c - t]).sum(1)
            pred = dict(direct=direct, margin=ordinary, blend=(ordinary + direct) / 2)
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(x2, tr)
                test = st(x2[te])
                for pen in (120, 600):
                    raw = m.expit(test @ m.logistic(train, y[tr], penalty=pen))
                    pred.setdefault("wide" + str(pen), np.zeros(len(y)))[te] = raw
                    for n in (1, 6):
                        actual = basis[q[tr], bins[code[tr]], :n]
                        coef = m.logistic(np.c_[train, 4 * actual], y[tr], penalty=pen)
                        value = m.expit((test @ coef[:-n])[:, None] + 4 * (basis[te, :, :n] @ coef[-n:]))
                        integrated = (value * prob[te]).sum(1)
                        key = ("odds" if n == 6 else "linear") + str(pen)
                        pred.setdefault(key, np.zeros(len(y)))[te] = integrated
                        pred.setdefault("half" + key, np.zeros(len(y)))[te] = (raw + integrated) / 2
            for scope, (r, reduce) in units.items():
                v = {k: reduce(((p - y) ** 2)[:, None]) for k, p in pred.items()}
                for k, a in v.items():
                    for ref in ("direct", "wide120"):
                        if k != ref:
                            g.summarize(
                                rows,
                                d.iloc[r].reset_index(drop=True),
                                "odds",
                                split,
                                scope,
                                ref + "_vs_" + k,
                                ["win"],
                                v[ref],
                                a,
                            )
                if scope == "round":
                    print(split, {k: round(float(a.mean()), 6) for k, a in v.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterolelever.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
