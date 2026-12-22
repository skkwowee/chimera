"""Sugilite. Win odds conditional on projected actions at the site.

Reproduce Iolite Pressure for the T side at distinct clocks. Keep its
ordinary logit prior and train the update with actual future movements,
losses and trade outcomes. Replace them on the held group by estimated
counts for all ten players, before applying the sigmoid. This plugs
means into the logit, not a full marginal over correlated paths.
Actual outcomes at test are diagnostic only. Development, spectator.
Primary is both vs pressure at the first decision per round.
"""

import numpy as np
import pandas as pd
from anatasescore16 import read as raw
from iolitenet16 import data, read
from iolitevalue16 import development, expit, fit, intercept, prepare, stats
from sugilitemove16 import path as move
from sugilitenet16 import OUT, SPLIT, add, path


def setup():
    z = add(data())
    d, h = development()[:2]
    _, u, rev = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True, return_inverse=True)
    reg, here, _, _, p, post = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    assert len(u) == 9020 and p["first"].sum() == 1808
    b = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], p["aim"][:, :7], p["aim"][:, :7] * p["first"][:, None]]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    full_y = d.win.to_numpy(float)
    row = demo[z["r"][u]]
    sign = np.where(z["order"][:, 0] < 5, 1.0, -1.0)

    def compact(a):
        return a[u] * sign[u, None]

    def losses(q):
        a = q.sum((2, 3))
        return compact(a[:, 1] - a[:, 0])

    def mobility(q):
        a = q.reshape(len(q), 2, 5, -1).sum(2)
        return compact((a[:, 0] - a[:, 1])[:, [0, 1, 2, 4, 5]])

    observed = np.c_[losses(z["truth"][..., [0, 2, 5, 6]].astype(float)), mobility(z["actions"].astype(float))]
    groups = dict(
        first=p["first"], all=np.ones(len(u), bool), pre=~post, post=post, quiet=p["first"] & (z["dead"][u].min(1) > 32)
    )

    def panel(s, extra=False):
        hazard = read(z, s, "route", path)
        motion = raw(z, s, "pool", move) / 65535

        def pair(a, b):
            return np.c_[losses(a), mobility(b)]

        common = hazard[..., [0, 2, 5, 6]]
        pred = dict(both=pair(common, motion[..., :8]), heads=pair(hazard[..., 7:], motion[..., 8:]), observed=observed)
        if extra:
            pred["still"] = pair(
                read(z, s, "still", path)[..., [0, 2, 5, 6]], raw(z, s, "still", move)[..., :8] / 65535
            )
        out = {}
        for train, test in zip(*z[s], strict=True):
            t, v = train[u], test[u]
            legal = np.isin(demo, np.unique(row[t]))
            assert not legal[z["r"][u[v]]].any()
            mu = reg[legal].mean(0)
            sd = reg[legal].std(0).clip(0.05)
            coef = fit(intercept(((reg[legal] - mu) / sd).clip(-5, 5)), full_y[legal], 100)
            prior = intercept(((here - mu) / sd).clip(-5, 5)) @ coef
            a = intercept(((b - b[t].mean(0)) / b[t].std(0).clip(0.05)).clip(-5, 5))
            base = fit(a[t], y[t], 300, prior[t])
            out.setdefault("pressure", np.zeros(len(u)))[v] = expit(prior[v] + a[v] @ base)
            for suffix, cols in (("", slice(None)), ("_loss", slice(0, 4)), ("_move", slice(4, None))):
                scale = 2.5
                x = np.c_[a[t], scale * observed[t, cols]]
                beta = fit(x, y[t], 300, prior[t])
                current = prior[v] + a[v] @ beta[: a.shape[1]]
                for k, panel_values in pred.items():
                    forecast = current + scale * panel_values[v, cols] @ beta[a.shape[1] :]
                    out.setdefault(k + suffix, np.zeros(len(u)))[v] = expit(forecast)
        if s == "strict":
            ix = groups["first"]
            np.testing.assert_allclose(((out["pressure"][ix] - y[ix]) ** 2).mean(), 0.181876930, atol=1e-8)
        return out

    return z, u, rev, fr, y, groups, panel


def main():
    z, u, rev, fr, y, groups, panel = setup()
    rows = []
    for s in SPLIT:
        out = panel(s, s == "strict")
        for label, ix in groups.items():
            for k, v in out.items():
                if k == "pressure":
                    continue
                for ref in ("pressure",) if k == "both" else ("pressure", "both"):
                    score = (v[ix] - y[ix]) ** 2
                    base = (out[ref][ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=label,
                            model=k,
                            ref=ref,
                            n=ix.sum(),
                            score=score.mean(),
                            base=base.mean(),
                            gain=(base - score).mean(),
                            forecast=v[ix].mean(),
                            observed=y[ix].mean(),
                            **stats(fr[ix], base - score),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sugiliteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and model=='both'").to_string(index=False))


if __name__ == "__main__":
    main()
