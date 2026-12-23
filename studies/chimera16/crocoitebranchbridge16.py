"""Does a good trade forecast help round win prediction after
damage exhausts the victim's HP? Fit only on that risk set. Use
one conditional model with a signed trade effect and average its
two logits after converting to probabilities. In the wrong-target
control only the trade probability changes. This is a predictive
decomposition, not a causal effect of forcing a trade.
"""

import numpy as np
import pandas as pd
from crocoitebranchtrade16 import FILE, at, data, exchange, features, g, m, plans
from crocoiteonsetcover16 import designs


def main():
    d, z, _ = data(FILE)
    y = d.win.to_numpy()[z["r"]].astype(float)
    base = designs(d, z)["surviving"]
    ally, x = features(z)
    trade = exchange(z)[0].any(1).astype(float)
    sign = np.where(z["j"] < 5, 1.0, -1.0)
    fatal = z["dmg"] >= at(z, -1)[np.arange(len(y)), z["j"], 5]
    units = plans(z, fatal)
    for name, h in dict(
        support=x["geometry"][:, 9] > 0,
        blocked=x["geometry"][:, 9] == 0,
        even=z["live"][:, :5].sum(1) == z["live"][:, 5:].sum(1),
    ).items():
        units[name] = plans(z, fatal & h)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        scores = {}
        for tr, te in zip(*cv, strict=True):
            train = tr & fatal
            held = te & fatal
            a, st = m.transform(base, train)
            test = st(base[held])
            direct = m.expit(test @ m.logistic(a, y[train], penalty=120))
            b = m.logistic(np.c_[a, 3 * sign[train] * trade[train]], y[train], penalty=120)
            logit = test @ b[:-1]
            left = m.expit(logit)
            right = m.expit(logit + 3 * sign[held] * b[-1])

            def save(key, v, held=held, scores=scores):
                scores.setdefault(key, np.zeros(len(y)))[held] = v

            save("direct", direct)
            for k in ("base", "geometry", "sequence", "wrong", "prior", "full"):
                t, s = m.transform(x[k], train)
                p = m.expit(s(x[k][held]) @ m.logistic(t, trade[train], penalty=65)) * ally[held].any(1)
                save(k, left + (right - left) * p)
                if k == "geometry":
                    save("blend", (direct + left + (right - left) * p) / 2)
                    extra = np.c_[base, sign[:, None] * x[k][:, 8:]]
                    u, v = m.transform(extra, train)
                    save("directgeo", m.expit(v(extra[held]) @ m.logistic(u, y[train], penalty=120)))
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((p - y) ** 2)[:, None]) for k, p in scores.items()}
            for k, v in err.items():
                if k != "geometry":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "trade",
                        split,
                        scope,
                        k + "_vs_geometry",
                        ["win"],
                        v,
                        err["geometry"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
