"""Estimate win value of the two-second change in live site access.
Approximate integration using expected changes instead of the unknown
joint distribution of movement and deaths. Fit movement coefficients
on training outcomes only. Compare fixed survivor locations.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuylinear16 import models
from crocoitebuynet16 import FILE as ROSTER
from crocoitebuystrata16 import slices
from crocoitec4move16 import FILE, future, reach


def values(x, y, delta, cv, prob, features):
    train = features["actual"]
    scores = {k: np.zeros(len(x)) for k in features if k != "actual"}
    for tr, te in zip(*cv, strict=True):
        a, st = m.transform(x, tr)
        b = m.logistic(np.c_[a, 4 * delta[tr], train[tr]], y[tr], penalty=120)
        n = a.shape[1]
        base = (st(x[te]) @ b[:n])[:, None] + np.arange(-5, 6) * 4 * b[n]
        for k in scores:
            correction = features[k][te] @ b[n + 1 :]
            scores[k][te] = (prob[te] * m.expit(base + correction[:, None])).sum(1)
    return scores


def main():
    d, z, bank = data(FILE)
    true, alive = future(d, z)
    now = reach(d, z, z["x"][:, 2])
    order = np.argsort(-now[:, :5].sum(1), axis=1, kind="stable")

    def changes(v):
        h = np.take_along_axis(v - now, order[:, None], axis=2)
        return 2 * np.c_[h[:, :5].sum(1), h[:, 5:].sum(1), h[:, :5].max(1), h[:, 5:].max(1)]

    x = models(d, z)["clock"]
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    target = np.stack([true, true > 0.6, (true > now + 0.08) & alive[:, :, None]], 3)
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    rows = []
    with np.load(ROSTER) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            prob = f[split + "_combined"][:, 10:21]
            cost, _ = price(x, win, delta, cv)
            pred = {k.removeprefix(split + "_"): v for k, v in bank.items() if k.startswith(split + "_")}
            feats = {k: changes(v[:, :, :, 0]) for k, v in pred.items()}
            feats["actual"] = changes(true)
            feats["freeze"] = changes(now * (1 - f[split + "_combined"][:, :10, None]))
            scores = values(x, win, delta, cv, prob, feats)
            scores["clock"] = (cost * prob).sum(1)
            errors = {}
            for k, v in pred.items():
                err = ((v - target) ** 2).mean(2)
                a = []
                for sl in (slice(0, 5), slice(5, 10)):
                    a.append(err[:, sl].sum(1) / z["live"][:, sl].sum(1)[:, None])
                errors[k] = np.c_[*a, (scores[k] - win) ** 2]
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                err = {k: reduce(v) for k, v in errors.items()}
                for k, v in err.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            meta,
                            "movement",
                            split,
                            scope,
                            k + "_vs_full",
                            ["T_reach", "T_near", "T_advance", "CT_reach", "CT_near", "CT_advance", "win"],
                            v,
                            err["full"],
                        )
                for k in ("clock", "freeze"):
                    g.summarize(
                        rows,
                        meta,
                        "value",
                        split,
                        scope,
                        k + "_vs_full",
                        ["win"],
                        reduce(((scores[k] - win) ** 2)[:, None]),
                        err["full"][:, [-1]],
                    )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4value.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
