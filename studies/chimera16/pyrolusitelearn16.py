"""Pyrolusite. Learn how much to trust previous exchange outcomes.

At each preplant wound +2 s clock, calibrate Tantalite Joint using
only previous information. In each outer panel, train a correction
on three inner groups of series whose forecasts were generated without
their own series. Regenerate expected gun damage inside those folds.
Each completed round gets one contribution to history. Each prediction
uses the full observed prefix in its own demo and no future observations.

Primary compares Learn with Half on strict development T-win Brier.
Learn estimates three coefficients for earlier T advantages beyond
expectation, earlier gun damage of today's survivors on this side,
and the within-round change in forecast. Train with Joint as a logit
offset. Keep the separate half equipment update fixed at evaluation
for both methods. No_gear and Joint omit this update. Fit a ridge of 5
on the three native logit increments, centered on zero. Other tests
are exploratory. Use alternative penalties, centering on hand weights,
round weighting, score and freeze economy, player reassignment, and
timing controls. Controlled comparisons always use the same update.
Strict omits both teams, event and map. Fixed-fit series intervals
exclude search and refitting uncertainty. No reserve observations.
"""

import numpy as np
import pandas as pd
from columbiteform16 import rounds
from columbitevalue16 import DELTA, OUT, SET, assess, designs, development, fit, gather, groups, labels, sample, side
from pyrolusitenest16 import FILE as NEST
from pyrolusitenest16 import K, compact, partition
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from tantaliteprice16 import IDS

FILE = OUT / "pyrolusitelearn-updates-local.npz"


def odds(p):
    return logit(p.clip(1.0e-6, 1 - 1.0e-6))


def correction(x, y, p, w, prior, penalty):
    # Penalize coefficients on their native incremental logit scale.
    offset = odds(p)
    b = prior.copy()
    for _ in range(10):
        prob = expit(offset + x @ b)
        h = x.T @ ((w * prob * (1 - prob))[:, None] * x) + penalty * np.eye(len(b))
        step = np.linalg.solve(h, x.T @ (w * (y - prob)) - penalty * (b - prior))
        b += step
        if abs(step).max() < 1.0e-8:
            break
    assert np.isfinite(b).all()
    return b


def past(frame, z):
    # Collapse duplicate clocks by round, including only earlier scored rounds.
    r, a, inv, n = np.unique(z["r"], return_index=True, return_inverse=True, return_counts=True)
    demo = frame.groupby(["series", "demo"]).ngroup().to_numpy()[a]
    rd = frame["round"].to_numpy()[a]
    i, j = np.where((demo[:, None] == demo) & (rd[:, None] > rd))
    earlier = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(r), len(r)))
    skip = csr_matrix(((rd[i] - rd[j] > 1).astype(float), (i, j)), shape=earlier.shape)

    def update(val, delay=False):
        v = np.bincount(inv, weights=val) / n
        q = skip if delay else earlier
        return ((q @ v) / (10 + q @ np.ones(len(r))))[inv]

    return update, n[inv]


def strength(d, z):
    r, inv, prior, net, basis = rounds(z, d)
    rd = d.iloc[r]
    code = rd.groupby(["series", "demo"]).ngroup().to_numpy()
    number = rd["round"].to_numpy()
    i, j = np.where((code[:, None] == code) & (number[:, None] > number))
    from reefgrid16 import read as roster

    order = roster()[r, 0] // 5
    score = np.bincount(
        i, weights=np.where(order[i] == order[j], 1.0, -1.0) * (2.0 * rd.win.to_numpy()[j] - 1), minlength=len(r)
    )
    live = z["live"]
    counts = side(live)
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    gear = basis[:, :, 2]
    purchases = side(gear)[inv]
    context = np.c_[
        score[inv] / 30,
        (purchases[:, 0] - purchases[:, 1]) * 0.06,
        prior(gear) @ sign * 0.1,
        prior((2.0 * rd.win.to_numpy()[:, None] - 1) * sign) @ sign * 0.04,
    ]
    slots = np.roll(np.arange(10).reshape(2, 5), 1, axis=1).ravel()
    inputs = np.stack([prior(net)] + [prior(basis[:, :, k]) for k in range(basis.shape[2])], 2)
    lag = np.stack([prior(net, "lag")] + [prior(basis[:, :, k], "lag") for k in range(basis.shape[2])], 2)

    def average(x, w):
        return (x * w[:, :, None] * sign[None, :, None]).sum(1) * 0.5

    w = live / counts.repeat(5, axis=1)
    forms = np.stack(
        [average(inputs, w), average(inputs[:, slots], w), average(lag, w), average(inputs, np.ones_like(w) * 0.2)], 1
    )

    def estimate(tr):
        a = basis[tr].reshape(-1, basis.shape[2])
        b = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 5, a.T @ net[tr].ravel())
        return np.r_[1.0, -b]

    return r, partition(rd), inv, context, forms, estimate


def panel(z, d, s, bank, data):
    frame = d.iloc[z["r"]]
    r, code, inv, ctx, forms, estimate = data
    rc = dict(groups(d, dict(r=r, frame=d.iloc[r])))[s]
    update, weight = past(frame, z)
    held = bank["joint"][:, 71]
    y = z["win"].astype(float)
    result = dict(joint=held)
    rates = []
    full = bank["features"]
    train, test = bank["cv"]
    end = 0

    def put(k, p, mask):
        result.setdefault(k, np.zeros(len(y)))[mask] = p

    for outer, (tr, te) in enumerate(zip(train, test, strict=True)):
        rt, rv = rc[0][outer], rc[1][outer]
        np.testing.assert_array_equal(rt[inv], tr)
        np.testing.assert_array_equal(rv[inv], te)
        a = np.zeros_like(full)
        a[te] = full[te]
        a[tr] = bank["nested"][end : end + tr.sum()]
        end += tr.sum()
        # Gear-based damage expectations, fit in the corresponding fold.
        u = np.zeros((len(te), 4))
        u[te] = forms[te] @ estimate(rt)
        for k in range(K):
            which = tr & (code[inv] == k)
            u[which] = forms[which] @ estimate(rt & (code != k))
        p = a[:, 0]
        earlier = 4 * update(bank["gain"] - a[:, 1])
        shifted = 4 * update(bank["gain"] - a[:, 1], True)
        now = a[:, 4]
        x = np.c_[earlier, u[:, 0], now]
        fixed = odds(p[te])
        gear = bank["gear"][te]
        for k, v in {"half": x @ np.array([0.5, 0.5, 1.0]), "sum": x.sum(1), "gear": 0 * x[:, 0]}.items():
            put(k, expit(fixed + v[te] + gear), te)
        for key, m in [
            ("learn", x),
            ("weak", x),
            ("strong", x),
            ("round", x),
            ("anchored", x),
            ("score", ctx),
            ("both", np.c_[x, ctx]),
            ("team", np.c_[earlier, u[:, 3], now]),
            ("rotate", np.c_[earlier, u[:, 1], now]),
            ("lag", np.c_[shifted, u[:, 2], now]),
            ("quick", np.c_[x[:, :2], a[:, 5]]),
            ("slow", np.c_[x[:, :2], a[:, 6]]),
            ("prior", x[:, :2]),
            ("step", x[:, 2:]),
            ("no_form", x[:, [0, 2]]),
            ("no_up", x[:, 1:]),
        ]:
            prior = np.array([0.5, 0.5, 1.0]) if key == "anchored" else np.zeros(m.shape[1])
            w = 1 / weight[tr] if key == "round" else np.ones(tr.sum())
            w /= w.mean()
            penalty = {"weak": 1.0, "strong": 20.0}.get(key, 5.0)
            b = correction(m[tr], y[tr], p[tr], w, prior, penalty)
            delta = m[te] @ b
            put(key, expit(fixed + gear + delta), te)
            if key == "learn":
                rates.append(b)
                put("no_gear", expit(fixed + delta), te)
                put("reverse", expit(fixed + gear - delta), te)
                put("wrong_player", expit(fixed + gear + delta + b[1] * (u[te, 1] - u[te, 0])), te)
                put("stale", expit(fixed + gear + delta + b[2] * (a[te, 6] - now[te])), te)
    assert end == len(bank["nested"])
    assert all(np.isfinite(v).all() and (v > 0).all() and (v < 1).all() for v in result.values())
    print(s, "coefficient quantiles", np.round(np.quantile(rates, [0.1, 0.5, 0.9], 0), 3), flush=True)
    return result


def main():
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]]
    idx, _ = labels(z)
    x, count, forms, _ = designs(z, d)
    data = strength(d, z)
    rows = []
    save = {k: z[k] for k in ("r", "tick")}
    with np.load(NEST) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        np.testing.assert_array_equal(f["inner"], partition(frame))
        for s, cv in groups(d, dict(r=z["r"], frame=frame)):
            v = gather(SET, z, s)["joint"]
            pred, _ = fit(z, x, count, {k: forms[k] for k in ("count", "combined")}, idx, v, cv)
            gear = 0.5 * (odds(pred["combined"]) - odds(pred["count"]))
            features = compact(z, np.c_[v[:, :36], v[:, 71]], np.ones(len(idx), bool)).astype(float)
            ans = panel(
                z,
                d,
                s,
                dict(
                    joint=v, features=features, nested=f[s], cv=cv, gear=gear, gain=(DELTA[IDS[idx]] > 0).astype(float)
                ),
                data,
            )
            if s == "strict":
                with np.load(OUT / "columbiteblend-win-local.npz") as base:
                    for k in ("half", "sum", "joint"):
                        np.testing.assert_allclose(base[k], ans[k], atol=1.0e-6)
                save.update(ans)
            assess(rows, z, frame, s, "win", z["win"], ans, ["learn", "both", "anchored"])
            print(s, {k: round(((p - z["win"]) ** 2).mean(), 7) for k, p in ans.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pyrolusitelearn.csv", index=False, float_format="%.9f")
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
