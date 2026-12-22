"""Kornerupine. Integrate over future site and survivors for T wins.

Fit the original Pressure model and also a regression on the same
features plus the true state at plant, observed only in training rows.
On held rows evaluate all seven possible states and average the odds
after the sigmoid. Compare averaging before the sigmoid, alternative
state forecasts, and adding an expected T minus CT difference for
different player roles. Role forecasts are marginal and do not condition
on state. Actual held outcomes are diagnostics only. Leave already
planted reads unchanged. Primary strict first integrated vs Pressure.
Development only.
"""

import numpy as np
import pandas as pd
from iolitenet16 import data
from iolitevalue16 import development, expit, fit, intercept, prepare, stats
from kornerupinecount16 import path
from kornerupinescore16 import FILE, read
from sugilitenet16 import OUT, SPLIT, add


def setup():
    z = add(data())
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    reg, here, _, _, p, post = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    assert len(u) == 9020 and p["first"].sum() == 1808
    b = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], p["aim"][:, :7], p["aim"][:, :7] * p["first"][:, None]]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    full_y = d.win.to_numpy(float)
    row = demo[z["r"][u]]
    groups = dict(first=p["first"], all=np.ones(len(u), bool), pre=~post, early=p["first"] & ~post)
    with np.load(FILE) as bank:
        pre = bank["u"]
        np.testing.assert_array_equal(pre, u[~post])
        np.testing.assert_array_equal(y[~post], bank["win_t"])
        truth = np.eye(7)[bank["state"]]
        roles = bank["roles"].astype(float)

    def extend(a):
        q = np.zeros((len(u), a.shape[1]))
        q[~post] = a
        return q

    def gap(a):
        sides = a.reshape(-1, 2, 5, 7).sum(2)
        return extend(sides[:, 0] - sides[:, 1])

    state = extend(truth)
    actual = gap(roles)

    def panel(s):
        q = read(pre, s, "count", path)
        joint = extend(q[:, :7])
        alt = extend(q[:, 7:14])
        role = read(pre, s, "role")
        pred = gap(role[:, 7:77])
        head = gap(role[:, 77:])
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
            pressure = expit(prior[v] + a[v] @ base)

            def save(k, value, v=v, pressure=pressure):
                out.setdefault(k, np.zeros(len(u)))[v] = np.where(post[v], pressure, value)

            save("pressure", pressure)
            scale = 3.0

            def update(features, a=a, t=t, v=v, prior=prior, scale=scale):
                x = np.c_[a[t], scale * features[t]]
                beta = fit(x, y[t], 300, prior[t])
                current = prior[v] + a[v] @ beta[: a.shape[1]]
                return current, scale * beta[a.shape[1] :]

            current, delta = update(state)
            values = expit(current[:, None] + delta)
            integrated = (values * joint[v]).sum(1)
            save("integrated", integrated)
            save("mix", 0.5 * integrated + 0.5 * pressure)
            save("coarse", (values * alt[v]).sum(1))
            save("mean", expit(current + joint[v] @ delta))
            save("observed", (values * state[v]).sum(1))
            for name, ix in [("roles", list(range(7))), ("support", [5]), ("contact", [2, 3, 4])]:
                current, delta = update(actual[:, ix])
                for suffix, risk in (("", pred), ("_head", head), ("_seen", actual)):
                    save(name + suffix, expit(current + risk[v][:, ix] @ delta))
        if s == "strict":
            ix = groups["first"]
            np.testing.assert_allclose(((out["pressure"][ix] - y[ix]) ** 2).mean(), 0.181876930, atol=1e-8)
        return out

    return fr, y, groups, panel


def main():
    fr, y, groups, panel = setup()
    rows = []
    for s in SPLIT:
        out = panel(s)
        for label, ix in groups.items():
            for k, v in out.items():
                if k == "pressure":
                    continue
                for ref in ("pressure",) if k == "integrated" else ("pressure", "integrated"):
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
    df.to_csv(OUT / "kornerupineprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and model=='integrated'").to_string(index=False))


if __name__ == "__main__":
    main()
