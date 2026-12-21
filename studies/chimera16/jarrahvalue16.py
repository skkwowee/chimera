"""Jarrah. Does pricing three-second casualty branches improve T-win Brier?

Strict, all regular preplant development pauses, equal weight, Conditional
versus Direct is primary. The two heads share features from the identical
cutoff: team sizes, resources, clock, freeze purchases, roster changes,
C4 travel and pressure, relative site motion, and team peaks of current
and projected optical pressure. No predictions from other folds or models
enter fitting. Equal treatment of all training pauses. Strict excludes
event, both teams and map. Teams allows the map, Maps may share series.

For each training pause label the terminal class using Irokobank. The
seven classes are no death, T dies first with no trade / surviving trade /
trader also dies, and the same three cases with CT first. The endpoints
omit unrelated casualties. Coarse only sees the side losing the first
player. Add uses one logit shift per nonempty class. Conditional also
includes what fraction of each current roster is necessarily lost in
that class and whether this would exhaust that side, including potential
cost interactions with a current manpower disadvantage. These are soft
covariates, not terminal rules. Empty-support hypothetical branches are
still priced. Price integrates over every class at inference, using only
held probabilities. Parallel replaces the weights but keeps every price.
Direct and branch heads use logistic ridge (100 on standardized current
predictors, 10 on raw branch predictors). Fixed penalty scales account
for repeated clocks. No calibration on previously held scores.

The strict Sumac Average comparison is exploratory after extensive
development search. Transfer adds the conditional-minus-direct log odds
change to Sumac. Anchored applies this shift to each branch separately
before integrating. Holding Sumac fixed permits testing an incremental
change without training on its forecasts. Simple repeats the comparison
using only Iroko's roster, resource and clock fields. This diagnostic
was added after seeing that the richer direct head was weaker than
Iroko Stock. First is the earliest eligible
pause per round. Active uses a held Sequence probability of any casualty
of at least 50 percent. Review balances series, rounds and pauses. Gains
are Brier reductions. Intervals resample entire series at fixed forecasts.
Overlapping development panels and repeated decisions about architecture
preclude independent confirmation and causal conclusions.
"""

from time import monotonic

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from order16 import weights
from scipy.optimize import minimize
from scipy.special import expit, logit
from sumacbuy16 import evaluate
from sumaccal16 import stream


def inputs(t, d):
    r = t["r"]
    live = t["live"]
    frame = d.iloc[r].reset_index(drop=True)
    history = stream(frame, live)
    n = len(r)
    count = live.reshape(n, 2, 5).sum(2)
    assert (count > 0).all()
    a, b = count.T
    sec = frame.seconds.to_numpy()
    np.testing.assert_array_equal(t["roster"][:, 3:5], count)
    with np.load(OUT / "oakgrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["live"], live)
        np.testing.assert_array_equal(f["left"], 115 - sec)
        pressure = f["context"]
        carrier = f["carrier"]
        focus = f["focus"]
    with np.load(OUT / "wakeroute-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["lags"], [128, 96, 64, 32, 0])
        routes = f["dist"][np.arange(n), focus]

    def sums(v):
        return (v * live).reshape(n, 2, 5).sum(2)

    def max_link(v):
        # Irokobank indexes each victim, then their five opponents.
        return v.reshape(n, 2, 25).max(2)

    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0]
    gear = freeze[:, :, 2] / 5000
    launch = gear.reshape(n, 2, 5).sum(2)
    money = (freeze[:, :, 3] / 5000).reshape(n, 2, 5).sum(2)
    quality = freeze[:, :, 12:16].sum(2) > 0
    power = t["kit"][:, :, 2]
    hp = t["kit"][:, :, 0]
    economy = np.c_[
        launch,
        money,
        sums(quality),
        sums(power) / count,
        sums(hp) / count,
        sums(power - gear),
        sums(power * hp),
        sums(power > 0.75),
        sums(t["kit"][:, :, 8]),
    ]
    at = np.exp(-routes[:, -1] / 800)
    closing = ((routes[:, -3] - routes[:, -1]) / 200).clip(-1, 1)
    movement = np.c_[
        sums(at),
        sums(at * hp),
        sums(at * closing),
        sums(at * power),
        (carrier * closing).sum(1),
        (carrier * at).sum(1),
        sums(t["move"][:, :, 0]),
    ]
    deadline = np.exp(-(115 - sec) / 20)
    temporal = np.c_[
        history["age"] / 60,
        history["changed"],
        history["loss"],
        history["age"] == 0,
        (a - b) * deadline,
        deadline * sums(at)[:, 0],
        count * deadline[:, None],
        (sec >= 100) & ~carrier.any(1),
    ]
    state = t["state"]
    aim = state[..., 2] * state[..., 16]
    optical = np.c_[
        max_link(aim * state[..., 0]),
        max_link(aim * state[..., 9]),
        max_link(aim * t["forward"][..., 0]),
        max_link(state[..., 0]),
        max_link(state[..., 13]),
        max_link(state[..., 9]),
        max_link(state[..., 15]),
    ]
    x = np.c_[t["roster"], economy, pressure, movement, temporal, optical].astype(float)
    assert np.isfinite(x).all()
    return x, count, history, frame


def branches(count):
    n = len(count)
    codes = np.broadcast_to(np.eye(7)[None, :, 1:], (n, 7, 6))
    side = np.stack([codes[:, :, :3].sum(2), codes[:, :, 3:].sum(2)], 2)
    losses = np.array([[0, 0], [1, 0], [1, 1], [2, 1], [0, 1], [1, 1], [1, 2]])
    size = count[:, None, :]
    fraction = np.minimum(losses / size, 1.0)
    danger = (size < size[:, :, ::-1]) * fraction
    empty = losses >= size
    return dict(
        direct=codes[:, :, :0],
        coarse=side,
        add=codes,
        conditional=np.concatenate([codes, fraction, danger, empty], axis=2),
    )


def logistic(train, branch, y):
    # Intercept-only curvature as a fixed Cholesky preconditioner.
    # The penalty stays on coefficients in the original design.
    x = np.c_[np.ones(len(train)), train, branch]
    penalty = np.r_[0.0, np.full(train.shape[1], 100.0), np.full(branch.shape[1], 10.0)]
    mean = y.mean()
    intercept = logit(mean)
    hessian = mean * (1 - mean) * (x.T @ x) + np.diag(penalty)
    root = np.linalg.inv(np.linalg.cholesky(hessian))
    sign = 1.0 - 2.0 * y

    def loss(flat):
        b = root.T @ flat
        score = x @ b + intercept
        value = np.logaddexp(0.0, sign * score).sum() + 0.5 * (penalty * b) @ b
        grad = x.T @ (expit(score) - y) + penalty * b
        return value, root @ grad

    opt = minimize(
        loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(gtol=1.0e-6, ftol=1.0e-12, maxiter=200)
    )
    assert opt.success, opt.message
    b = root.T @ opt.x
    b[0] += intercept
    return b


def prices(t, d, s, x, counts):
    r = t["r"]
    tr, te = folds(d, r, s)
    target = t["end"]
    y = t["won"]
    np.testing.assert_array_equal(y, d.win.to_numpy()[r])
    assert (te.sum(0) == 1).all()
    scenarios = branches(counts)
    out = {name: np.full((len(r), 7), np.nan) for name in scenarios}
    for fold, (train, hold) in enumerate(zip(tr, te, strict=True)):
        assert not np.intersect1d(r[train], r[hold]).size
        u = design(x, train)
        a = u[train]
        v = u[hold]
        n = a.shape[1] + 1
        for key, block in scenarios.items():
            # Only legal training rows index the realized scenario.
            b = logistic(a, block[train, target[train]], y[train])
            if s == "strict" and fold == 0 and key in ("direct", "conditional"):
                from sklearn.linear_model import LogisticRegression

                # Rescale branch columns to recover their lower penalty.
                raw = block[train, target[train]]
                scale = np.sqrt(10.0)
                check = LogisticRegression(C=0.01, max_iter=1200, tol=1.0e-9)
                check.fit(np.c_[a, raw * scale], y[train])
                for index in (0, 3):
                    expected = check.predict_proba(np.c_[v, block[hold, index] * scale])[:, 1]
                    np.testing.assert_allclose(
                        expected, expit(b[0] + v @ b[1:n] + block[hold, index] @ b[n:]), atol=0.0001
                    )
            current = b[0] + v @ b[1:n]
            out[key][hold] = expit(current[:, None] + block[hold] @ b[n:])
    assert all(np.isfinite(p).all() for p in out.values())
    assert (np.ptp(out["direct"], axis=1) == 0).all()
    return out


def odds(p):
    return logit(np.clip(p, 1.0e-7, 1 - 1.0e-7))


def integrate(t, s, values):
    r = t["r"]

    def forecast(model):
        (p,) = load(f"irokonet-{s}-{model}", r, "pred")
        q = p[:, 22:29].astype(float)
        np.testing.assert_allclose(q.sum(1), 1.0, atol=2.0e-6)
        return p[:, 0].astype(float), q

    seq, p = forecast("sequence")
    par, q = forecast("parallel")
    price = values["conditional"]
    bank = dict(
        direct=values["direct"][:, 0],
        sequence=seq,
        iroko_parallel=par,
        conditional=(price * p).sum(1),
        parallel=(price * q).sum(1),
        add=(values["add"] * p).sum(1),
        coarse=(values["coarse"] * p).sum(1),
    )
    # Preserve exact raw Sequence weights and event ordering for downstream checks.
    return bank, p, price


def transfer(bank, p, price, r, policy):
    (anchor,) = load(f"sumacblend-strict-{policy}", r, "average")
    base = odds(anchor) - odds(bank["direct"])
    return dict(
        **bank,
        sumac=anchor,
        transfer=expit(base + odds(bank["conditional"])),
        anchored=(p * expit(base[:, None] + odds(price))).sum(1),
    )


def record(rows, t, frame, history, s, bank, p, price):
    y = t["won"]
    r = t["r"]
    a, b = t["live"].reshape(len(y), 2, 5).sum(2).T
    scopes = dict(
        all=np.arange(len(y)),
        first=history["first"],
        active=np.flatnonzero(p[:, 0] <= 0.50),
        balanced=np.flatnonzero(a == b),
    )
    for policy in ("clock", "review"):
        table = transfer(bank, p, price, r, policy) if s == "strict" else bank
        checks = [
            ("direct", "conditional"),
            ("direct", "coarse"),
            ("direct", "add"),
            ("coarse", "conditional"),
            ("add", "conditional"),
            ("parallel", "conditional"),
            ("sequence", "direct"),
            ("sequence", "conditional"),
            ("iroko_parallel", "parallel"),
        ]
        checks.extend(
            (key, "simple_conditional")
            for key in ("simple_direct", "simple_add", "simple_coarse", "simple_parallel", "conditional", "sequence")
        )
        checks.append(("simple_direct", "direct"))
        if s == "strict":
            checks.extend([("sumac", key) for key in ("direct", "conditional", "transfer", "anchored")])
        assert all(np.all((u >= 0) & (u <= 1)) for u in table.values())
        for scope, idx in scopes.items():
            f = frame.iloc[idx]
            use = table
            w = weights(f) if policy == "review" else np.ones(len(f))
            before = len(rows)
            evaluate(
                rows,
                s,
                policy,
                scope,
                f,
                y[idx],
                {key: v[idx] for key, v in use.items()},
                checks,
                weights(f) if policy == "review" else np.ones(len(f)),
            )
            for row in rows[before:]:
                delta = use[row["model"]][idx] - use[row["ref"]][idx]
                row["mean_abs"] = np.average(abs(delta), weights=w)
                row["rms"] = np.sqrt(np.average(delta**2, weights=w))
                row["above1"] = (abs(delta) > 0.01).sum()


def main():
    tic = monotonic()
    d = development()[0]
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "roster", "live", "state", "kit", "move", "forward", "won", "end")}
    r = t["r"]
    x, counts, history, frame = inputs(t, d)
    rows = []
    for s in SPLITS:
        v = prices(t, d, s, x, counts)
        bank, p, price = integrate(t, s, v)
        small = prices(t, d, s, t["roster"].astype(float), counts)
        simple, _, simple_price = integrate(t, s, small)
        for k in ("direct", "conditional", "parallel", "coarse", "add"):
            bank["simple_" + k] = simple[k]
        table = transfer(bank, p, price, r, "clock") if s == "strict" else bank
        file = OUT / f"jarrahvalue-{s}-part-local.npz"
        np.savez(file, r=r, price=price, simple_price=simple_price, **table)
        file.replace(OUT / f"jarrahvalue-{s}-local.npz")
        record(rows, t, frame, history, s, bank, p, price)
        primary = next(row for row in rows if row["split"] == s)
        print(
            s,
            round(monotonic() - tic, 2),
            {k: round(primary[k], 7) for k in ("base", "score", "gain", "low", "high")},
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "jarrahvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
