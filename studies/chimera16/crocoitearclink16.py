"""Can anticipating a hit from a different opponent improve death or win?
The landmark is half a second after injury, while both players are alive.
Keep early and late first hits separate. Include every eligible outcome.
Conditional regressions train with actual alternate-hit indicators and
integrate over their predicted probabilities on held rounds.
"""

import numpy as np
import pandas as pd
from crocoitearcview16 import g, m, prepare


def forecast(x, cv, y, lag):
    late = (lag > 16) & (lag <= 128)
    obs = np.c_[y[:, 1], lag <= 16, late, y[:, 2:]]
    assert np.array_equal(obs[:, 0], obs[:, 1] + obs[:, 2])
    out = np.zeros_like(obs)
    linked = np.zeros_like(y[:, 2:])
    staged = linked.copy()
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(x, tr)
        held = st(x[te])
        coef = np.stack([m.logistic(base, t, penalty=60) for t in obs[tr].T], 1)
        out[te] = m.expit(held @ coef)
        for k, target in enumerate(obs[tr, 3:].T):
            for count, result in ((1, linked), (2, staged)):
                f = obs[:, 0:1] if count == 1 else obs[:, 1:3]
                b = m.logistic(np.c_[base, 4 * f[tr]], target, penalty=60)
                p = out[te, :1] if count == 1 else out[te, 1:3]
                p = p / np.maximum(1, p.sum(1, keepdims=True))
                intercept = held @ b[:-count]
                result[te, k] = (1 - p.sum(1)) * m.expit(intercept) + (
                    p * m.expit(intercept[:, None] + 4 * b[-count:])
                ).sum(1)
    return obs, out, linked, staged


def main():
    d, r, tick, models, y, link, other, _, _, i, j, lag, fresh, _, _, _ = prepare()
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        pred = {}
        for name in ("pair", "other", "full", "wrong", "stale"):
            obs, p, linked, staged = forecast(models[name], cv, y, lag)
            pred[name] = p
            if name == "other":
                pred["linked"] = np.c_[p[:, :3], linked]
                pred["staged"] = np.c_[p[:, :3], staged]
        for scope, mask in dict(all=r >= 0, fresh=fresh, closed=fresh & ~link).items():
            ids, inv = np.unique(r[mask], return_inverse=True)
            loss = {}
            for name, p in pred.items():
                out = np.zeros((len(ids), 5))
                np.add.at(out, inv, ((p - obs) ** 2)[mask])
                loss[name] = out / np.bincount(inv)[:, None]
            for name, v in loss.items():
                if name == "other":
                    continue
                a = 3 if name in ("linked", "staged") else 0
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    scope,
                    name + "_vs_other",
                    ["alternate", "early", "late", "death", "win"][a:],
                    v[:, a:],
                    loss["other"][:, a:],
                )
            if scope != "closed":
                continue
            for cut in (0.1, 0.2, 0.3, 0.4):
                p = pred["other"][:, 2]
                a = np.flatnonzero(mask & (p >= cut))
                a = a[np.lexsort((-p[a], tick[a], r[a]))]
                a = a[np.unique(r[a], return_index=True)[1]]
                if not len(a):
                    continue
                hit = a[obs[a, 2] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope=scope,
                        design="other",
                        endpoint="late",
                        cut=cut,
                        n=len(a),
                        eligible=len(ids),
                        hits=len(hit),
                        early=(lag[a] <= 16).sum(),
                        forecast=p[a].mean(),
                        observed=obs[a, 2].mean(),
                        median_s=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                    )
                )
                if cut == 0.2 and split == "strict":
                    for q in list(hit[:2]) + list(a[obs[a, 2] == 0][:2]):
                        print(
                            d.iloc[r[q]].demo,
                            d.iloc[r[q]]["round"],
                            tick[q] + 32,
                            g.slot(i[q]),
                            g.slot(j[q]),
                            p[q],
                            lag[q],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitearclink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
