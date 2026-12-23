"""Can forecasting a plant followed by conversion improve round wins?
Separate win functions for 12-second plant and no-plant branches.
The latter includes all later plants. Compare shared slopes with a
plant intercept, direct win and margin-only pricing. Training uses
observed two-second casualties. Mix conditional win under forecast
plant chances at each forecast margin. Held plant and margin are labels
only. Conditional conversion scores select actual plants at evaluation
and use Bayes conditioning on predicted margins.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, truth
from crocoitebuynet16 import FILE
from crocoitec4focus16 import e, models, target


def predict(x, y, h, delta, cv, prob):
    out = np.zeros((len(y), 7))
    ticks = 4 * np.arange(-5, 6)
    for tr, te in zip(*cv, strict=True):
        train, st = m.transform(x, tr)
        test = st(x[te])
        a = np.c_[train, 4 * delta[tr]]

        def logits(b, test=test):
            return (test @ b[:-1])[:, None] + ticks * b[-1]

        plant = m.expit(logits(m.logistic(a, h[tr], penalty=120)))
        base = m.expit(logits(m.logistic(a, y[tr], penalty=120)))
        shared = m.logistic(np.c_[a, 3 * h[tr]], y[tr], penalty=120)
        score = logits(shared[:-1])
        mix = m.expit(score) * (1 - plant) + m.expit(score + 3 * shared[-1]) * plant
        branch = []
        for v in (0, 1):
            mask = h[tr] == v
            branch.append(m.expit(logits(m.logistic(a[mask], y[tr][mask], penalty=120))))
        direct = m.expit(test @ m.logistic(train, y[tr], penalty=120))

        def avg(p, w=prob[te]):
            return (w * p).sum(1)

        hit = avg(plant * branch[1])
        out[te] = np.c_[
            direct,
            avg(base),
            avg(mix),
            avg((1 - plant) * branch[0]) + hit,
            avg(plant),
            hit,
            hit / avg(plant).clip(1e-8),
        ]
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1.00001
    return out


def main():
    d, z, bank = data(FILE)
    x = models(d, z)
    y = d.win.to_numpy()[z["r"]].astype(float)
    lag = target(z)
    h = (lag <= 768).astype(float)
    delta = truth(z)[1]
    units = groups(z)
    units["planted"] = plans(z, h > 0)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split + "_combined"][:, 10:21]
        v = x["both"][:, -8:]
        arms = dict(both=x["both"], lean=np.c_[x["clock"], v])
        if split == "strict":
            arms["wrong"] = np.c_[x["current"], x["wrong"][:, -4:]]
        pred = {k: predict(a, y, h, delta, cv, p) for k, a in arms.items()}
        label = np.c_[y, y, y, y, h, h * y, y]
        for scope, (r, reduce) in units.items():
            err = {k: reduce((a - label) ** 2) for k, a in pred.items()}
            meta = d.iloc[r].reset_index(drop=True)
            if scope == "planted":
                g.summarize(
                    rows,
                    meta,
                    "conversion",
                    split,
                    scope,
                    "lean_vs_both",
                    ["win_given_plant"],
                    err["lean"][:, [6]],
                    err["both"][:, [6]],
                )
                print(split, scope, {k: round(float(a[:, 6].mean()), 6) for k, a in err.items()}, flush=True)
                continue
            for k, a in err.items():
                g.summarize(
                    rows,
                    meta,
                    "win",
                    split,
                    scope,
                    k + "_vs_split",
                    ["direct", "margin", "shared"],
                    a[:, :3],
                    a[:, [3]].repeat(3, 1),
                )
                if k != "both":
                    g.summarize(
                        rows,
                        meta,
                        "context",
                        split,
                        scope,
                        k + "_vs_both",
                        ["direct", "margin", "shared", "split", "plant", "plant_win"],
                        a[:, :6],
                        err["both"][:, :6],
                    )
            if scope == "round":
                print(split, scope, {k: a[:, :6].mean(0).round(6).tolist() for k, a in err.items()}, flush=True)
        for cut in (0.4, 0.5, 0.65):
            v = pred["both"][:, 5]
            ids = e.first_crossing(z, v, cut)
            hit = ids[(h * y)[ids] > 0]
            if len(hit):
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design="both",
                        endpoint="plant_win",
                        n=len(ids),
                        eligible=len(np.unique(z["r"])),
                        hits=len(hit),
                        cut=cut,
                        forecast=v[ids].mean(),
                        observed=len(hit) / len(ids),
                        median_plant_s=np.median(lag[hit]) / 64,
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechoplant.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
