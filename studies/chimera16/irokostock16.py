"""Iroko. Fixed logistic spectator controls at preplant development pauses.

Primary fixed before scoring: T-win Brier for Optical vs Stock with one
vote per strict held clock. Stock adapts the Balsa 25-cell roster recipe
to T versus CT, using the clock, roster, equipment and past death ages.
There is no focal injury, and planted is always false. Optical adds both
sides' current and earlier angular pressure, proximity, opposing sight,
smoke, potential crossfire and projected lines from movement. A geometric
line or heading is not evidence of actual awareness. No sound history.

Four independent L2 logistic regressions per design, C=.05. Forecast
T win, any first death by +64 or +192 ticks, and the first killer traded
by +192 ticks. All forecasts unconditional at the pause. Short rounds,
ties and non-gun deaths retained. Lower dying slot breaks first ties.
Read all first weapons from the raw death tape. A trade requires the
opposing killer to die strictly later to a gun fired by another member
of the first victim's team who remains alive through that returning tick.
A delayed utility kill credited to an absent source cannot be traded.
The horizon is three seconds after the pause, not after the first kill.

Strict folds exclude event, both teams and map. Teams allow map overlap.
Maps hold out only map, allowing series overlap across maps. Sumac Average
uses the same strict folds but extensive previous development selection.
Compare it only on strict as an exploratory benchmark, never as an input.
Alerts are the earliest pause per round exceeding or matching .50 for
a death or .10 for a trade. Half and second count correct calls with
at least that lead in seconds to the forecast event. Initial_half and
initial_second count correct calls with that lead to the first death.
First per round selects by time before scoring. Review balances
series, rounds and pauses. Positive gain reduces Brier. Series bootstrap
intervals hold forecasts fixed. Repeated clocks and all split diagnostics
come from the same development panel. No independent confirmation.
"""

from time import monotonic

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsastock16 import controls
from balsavalue16 import design
from birchflow16 import load
from cedarview16 import first
from competition16 import degrees
from estuarygrid16 import read
from history16 import OUT, development
from order16 import weights
from reefhelp16 import flash
from scipy.optimize import minimize
from scipy.special import expit, logit
from sumacbuy16 import evaluate
from tidetail16 import intervals


def mortality(z):
    """Raw absolute times for all deaths, including attributed utility."""
    e = np.load(OUT / "popfire-local.npz")["events"]
    e = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    n = len(z["r"])
    key = 10 * e[:, 0] + e[:, 3]
    assert len(np.unique(key)) == len(key)
    lookup = np.full(10 * (1 + max(e[:, 0].max(), z["r"].max())), -1)
    lookup[key] = np.arange(len(e))
    idx = lookup[10 * z["r"][:, None] + np.arange(10)]
    dt = np.where(idx >= 0, e[idx, 1] - z["tick"][:, None], 99999)
    np.testing.assert_array_equal(dt > 0, z["live"])
    np.testing.assert_array_equal(np.where((dt > 0) & (dt <= 320), dt, 999), z["died"])
    assert ((dt == 99999) | (dt <= z["remaining"][:, None])).all()
    # Only the elapsed ages of already observed deaths enter Stock.
    past = np.exp(np.minimum(dt, 0) / 128) * (dt <= 0)
    authored = np.where(idx >= 0, e[idx, 2], -1)
    gun = (idx >= 0) & (e[idx, 4] == 1)
    death = z["died"]
    k = np.arange(n)
    victim = death.argmin(1)
    lag = death[k, victim]
    attacker = authored[k, victim]
    returned = death[k, attacker]
    helper = authored[k, attacker]
    traded = (
        (attacker >= 0)
        & (attacker // 5 != victim // 5)
        & z["live"][k, attacker]
        & (returned > lag)
        & (returned <= 192)
        & gun[k, attacker]
        & (helper >= 0)
        & (helper // 5 == victim // 5)
        & (helper != victim)
        & z["live"][k, helper]
        & (death[k, helper] > returned)
    )
    assert (lag[traded] < 192).all()
    print(
        "deaths by 1s,3s,trades,non-gun openers traded",
        (lag <= 64).sum(),
        (lag <= 192).sum(),
        traded.sum(),
        (traded & ~gun[k, victim]).sum(),
        flush=True,
    )
    return past, lag, traded, returned


def roster(z, past):
    x = z["x"][:, -1]
    n = len(x)
    live = z["live"]
    sec = (z["tick"] - z["start"]) / 64
    size = live.reshape(n, 2, 5).sum(2)
    loss = past.reshape(n, 2, 5).sum(2)
    frame = np.c_[
        np.ones(n),
        sec / 90,
        sec > 60,
        sec > 85,
        np.zeros((n, 2)),
        size[:, 0],
        size[:, 0] == 1,
        loss[:, 0],
        size[:, 1],
        size[:, 1] == 1,
        loss[:, 1],
    ]
    equipment = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 5000,
            x[:, :, 8].clip(0, 30) / 30,
            x[:, :, 8] > 0,
            x[:, :, 9],
            x[:, :, 10],
            x[:, :, 11],
            flash(z),
        ],
        axis=2,
    )
    total = (equipment * live[:, :, None]).reshape(n, 2, 5, 9).sum(2)
    matrix = controls(dict(live=live, roster=frame, resource=total, side=np.ones(n), r=z["row"]))
    # Remove structurally constant fields and repeated controls when
    # T is always the first side and all clocks are preplant.
    return np.delete(matrix, [0, 4, 5, 30, 31, 62], axis=1)


def optical(z):
    n = len(z["row"])
    live = z["live"]
    side = np.arange(10) // 5
    opp = (side[:, None] != side) & live[:, :, None] & live[:, None, :]
    cols = []

    def peak(values):
        cols.append(values.reshape(n, 2, 5, 10).max((2, 3)))

    for pos, sample in enumerate((1, -1)):
        x = z["x"][:, sample]
        aim = np.exp(-degrees(x) / 10) * opp
        delta = x[:, :, None, :3] - x[:, None, :, :3]
        near = np.exp(-np.linalg.norm(delta, axis=3) / 700) * opp
        wall = z["wall"][:, pos]
        smoke = z["screen"][:, pos]
        clear = wall & ~smoke
        peak(near * aim)
        peak(clear * aim)
        peak(smoke * aim)
        peak(near * clear)
        if sample == -1:
            ready = ~flash(z) & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
            pressure = aim * ready[:, :, None] * clear
            cols.append(near.max((1, 2)))
            peak(aim)
            peak(pressure)
            peak(pressure * pressure.transpose(0, 2, 1))
            # Second best attacking ally covering the same target.
            joint = np.partition(pressure, -2, axis=1)[:, -2]
            cols.append(joint.reshape(n, 2, 5).max(2)[:, ::-1])
            predicted = z["line"][:, :2].max(1)
            peak(predicted * aim)
            peak(predicted * aim * ~clear)
            peak(predicted * aim * near)
    return np.column_stack(cols)


def solve(train, y, test):
    """Fit four independent penalized logits together with one batched matrix product.

    Use counts at the intercept-only solution to precondition each Hessian.
    Coefficients have penalty 1/C = 20, excluding the intercept. This is
    the same objective as four LogisticRegression(C=.05) calls.
    """
    u = np.c_[np.ones(len(train)), train]
    v = np.c_[np.ones(len(test)), test]
    penalty = np.full(u.shape[1], 20.0)
    penalty[0] = 0.0
    rates = y.mean(0)
    assert ((rates > 0) & (rates < 1)).all()
    start = logit(rates)
    h = (rates * (1 - rates))[:, None, None] * (u.T @ u) + np.diag(penalty)
    transform = np.linalg.inv(np.linalg.cholesky(h))

    def beta(flat):
        return np.einsum("kij,ki->jk", transform, flat.reshape(len(rates), -1))

    def objective(flat):
        b = beta(flat)
        score = u @ b + start
        value = np.logaddexp(0.0, (1.0 - 2.0 * y) * score).sum() + 0.5 * (penalty[:, None] * b**2).sum()
        grad = u.T @ (expit(score) - y) + penalty[:, None] * b
        return value, np.einsum("kij,jk->ki", transform, grad).ravel()

    result = minimize(
        objective,
        np.zeros(u.shape[1] * len(rates)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=200, gtol=1.0e-6, ftol=1.0e-12),
    )
    assert result.success, result.message
    return expit(v @ beta(result.x) + start)


def forecast(d, r, x, stock, y, s):
    train, test = folds(d, r, s)
    assert (test.sum(0) == 1).all()
    if s == "strict":
        with np.load(OUT / "oakgrid-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["strict_train"], train)
            np.testing.assert_array_equal(f["strict_test"], test)
    bank = {}
    for name, k in (("stock", stock), ("optical", x.shape[1])):
        p = np.full(y.shape, np.nan)
        for fold, (a, b) in enumerate(zip(train, test, strict=True)):
            if name == "stock":
                series = d.series.to_numpy()[r]
                if s != "maps":
                    assert not np.intersect1d(series[a], series[b]).size
                if s != "teams":
                    arena = d["map"].to_numpy()[r]
                    assert not set(arena[a]) & set(arena[b])
            u = design(x[:, :k], a)
            p[b] = solve(u[a], y[a], u[b])
            if s == "strict" and fold == 0:
                from sklearn.linear_model import LogisticRegression

                for col, outcome in enumerate(y[a].T):
                    model = LogisticRegression(C=0.05, tol=1.0e-9, max_iter=1500)
                    expected = model.fit(u[a], outcome).predict_proba(u[b])[:, 1]
                    np.testing.assert_allclose(expected, p[b, col], atol=1.0e-4)
        assert np.isfinite(p).all()
        for key, value in zip(("", "64", "192", "_trade"), p.T, strict=True):
            bank[name + key] = value
    return bank


def alarms(rows, frame, s, key, p, y, lag, trigger, task, initial):
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    selected = np.flatnonzero(p >= trigger)
    if not len(selected):
        return
    c = selected[first(group[selected], frame.seconds.to_numpy()[selected], -selected)]
    good = y[c].astype(bool)
    counts = dict()
    if frame.series.iloc[c].nunique() > 1:
        ci = intervals(frame.iloc[c], np.ones(len(c)) / len(c), good[:, None].astype(float))
        counts.update(rate_low=ci["series_low"][0], rate_high=ci["series_high"][0])
    rows.append(
        dict(
            split=s,
            policy="clock",
            scope="alert",
            task=task,
            model=key,
            threshold=trigger,
            n=len(c),
            rounds=len(c),
            series=frame.series.iloc[c].nunique(),
            changed=np.nan,
            eligible_rounds=len(np.unique(group)),
            positive_rounds=len(np.unique(group[y.astype(bool)])),
            hits=good.sum(),
            misses=(~good).sum(),
            obs=good.mean(),
            mean=p[c].mean(),
            initial_half=(good & (initial[c] >= 32)).sum(),
            initial_second=(good & (initial[c] >= 64)).sum(),
            half=(good & (lag[c] >= 32)).sum(),
            second=(good & (lag[c] >= 64)).sum(),
            median_seconds=np.median(lag[c][good]) / 64 if good.any() else np.nan,
            **counts,
        )
    )


def report(rows, d, z, s, b, y, lag, trade_time):
    r = z["row"]
    f = d.iloc[r].reset_index(drop=True)
    once = first(z["r"], z["tick"], -np.arange(len(r)))
    all_rows = np.arange(len(r))
    for col, (suffix, goal) in enumerate(
        zip(("", "64", "192", "_trade"), ("win", "death64", "death192", "trade"), strict=True)
    ):
        base = "stock" + suffix
        model = "optical" + suffix
        for policy in ("clock", "review"):
            current = {base: b[base], model: b[model]}
            tests = [(base, model)]
            if s == "strict" and goal == "win":
                current["sumac"] = load(f"sumacblend-strict-{policy}", r, "average")[0]
                tests.extend([("sumac", base), ("sumac", model)])
            for scope, idx in (("all", all_rows), ("first", once)):
                subset = f.iloc[idx]
                w = weights(subset) if policy == "review" else np.ones(len(idx))
                evaluate(
                    rows,
                    s,
                    policy,
                    scope,
                    subset,
                    y[idx, col],
                    {k: v[idx] for k, v in current.items()},
                    tests,
                    w,
                    task=goal,
                )
        if suffix:
            trade = goal == "trade"
            for key in (base, model):
                alarms(
                    rows, f, s, key, b[key], y[:, col], trade_time if trade else lag, 0.1 if trade else 0.5, goal, lag
                )


def main():
    tic = monotonic()
    z = read()
    d = development()[0]
    r = z["row"]
    assert len(r) == len(np.unique(r)) == 24968
    assert not z["x"][:, -1, :, 13].any()
    past, lag, trade, returned = mortality(z)
    stock = roster(z, past)
    x = np.c_[stock, optical(z)]
    assert np.isfinite(x).all()
    win = d.win.to_numpy()[r]
    y = np.c_[win, lag <= 64, lag <= 192, trade].astype(float)
    rows = []
    for s in SPLITS:
        bank = forecast(d, r, x, stock.shape[1], y, s)
        tmp = OUT / f"irokostock-{s}-part-local.npz"
        np.savez(tmp, r=r, **bank, y64=lag <= 64, y192=lag <= 192, trade=trade)
        tmp.replace(OUT / f"irokostock-{s}-local.npz")
        report(rows, d, z, s, bank, y, lag, returned)
        print(s, "complete", round(monotonic() - tic, 2), flush=True)
    table = pd.DataFrame(rows)
    for key in (
        "n",
        "rounds",
        "series",
        "demos",
        "changed",
        "changed_rounds",
        "hits",
        "misses",
        "eligible_rounds",
        "positive_rounds",
        "half",
        "second",
        "up",
        "demo_up",
    ):
        table[key] = table[key].astype("Int64")
    table.to_csv(OUT / "irokostock.csv", float_format="%.10f", index=False)


if __name__ == "__main__":
    main()
