"""Balsa. Does a future casualty margin help over the same direct controls?

Fixed primary: strict, one vote per Teakbank update, winner Brier for
Mask versus Direct. The target is a win by the side of the fallen player.
Every predictor is available at the second spectator landmark. Nothing
later than that landmark sets the sample or the allowable margins.

Fit separate L2 logistic models (C=.05) on legal training rows only.
Stock uses the roster and summed live equipment, plus clock and roster
interactions. Direct adds living players' health, sight, threat, recent
firing, movement, approximate acoustic cues and projected contact lines.
The margin model uses exactly the Direct inputs and predicts net losses
on the OTHER side minus further losses on the fallen player's side until
the earlier of death+128 ticks or round end. A distinct class represents
no additional death. Fit a conditional winner on the Direct inputs plus
net margin, sign and indicators for no death and a nonempty tied exchange.

At prediction time enumerate all classes. Add averages the conditional
logistic predictions under the predicted probabilities. Mask first
removes margins exceeding the number alive on the corresponding side,
then normalizes. No tie-breaking on future events, forced win, conditioning
on the actual margin or fitting to other models' held forecasts. An exact
margin absent from an outer training set receives zero probability.
Compare projected four-way margins to Teak Chain's corresponding forecast.
Predictions from Teak are frozen benchmarks only.

First keeps the earliest eligible update in each round and breaks ties by
row order. Balanced means equal live counts at this update. Strict holds
out the test event, both teams and current map. Team folds allow the map.
Map folds hold out one map and permit series overlap across different maps,
matching the original Teaknet comparison. Positive gain lowers Brier.
Intervals resample whole series with predictions fixed, not the fitting
process. Secondary refits use overlapping development data. No independent
confirmation, causal claims, or reconstruction of actual perception.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from teakbank16 import BANK

# Structure fixed by the initial eligibility (at least one friendly loss).
# Class zero is quiet. The second zero in NET denotes offsetting losses.
NET = np.r_[0, np.arange(-4, 6)]
QUIET = np.arange(len(NET)) == 0
CODES = np.where(QUIET, 0, 2 + np.sign(NET))
BRANCH = np.c_[NET, np.sign(NET), QUIET, CODES == 2]


def inputs(t):
    live = t["live"]
    n = len(live)
    count = live.reshape(n, 2, 5).sum(2)
    a, b = count.T
    assert (a >= 1).all() and (b >= 1).all() and (a <= 4).all()
    np.testing.assert_array_equal(t["roster"][:, [6, 9]], count)
    team = t["resource"]
    sec = t["roster"][:, 1]
    bomb = t["roster"][:, 5]
    side = t["side"].astype(float)
    stock = np.c_[
        t["roster"],
        team.reshape(n, -1),
        sec * side,
        bomb * side,
        np.eye(20)[(a - 1) * 5 + b - 1],
        (a - b) / (a + b),
        (team[:, 0, 0] - team[:, 1, 0]) / (a + b),
        team[:, 0, 2] / a,
        team[:, 1, 2] / b,
        side * (a - b),
        bomb * (a - b),
        sec * (a - b),
    ]

    def frames(key, size=5):
        return t[key].reshape(n, 10, size, -1)

    def peaks(x):
        return np.where(live[:, :, None], x, 0).reshape(n, 2, 5, -1).max(2).reshape(n, -1)

    stat = frames("stat")
    sight = frames("sight")
    hidden = frames("hidden")
    movement = frames("motion", 4)
    sound = t["sound"].reshape(n, 10, 2, 5)
    base = t["base"]
    # Pool within each side. The fallen player's marker and projected
    # contact rays are only defined for living friends.
    actor = np.concatenate(
        [
            1 - base[:, :, :1],
            base[:, :, 4:5] * (1 - base[:, :, 5:6]),
            sight[:, :, -1],
            hidden[:, :, -1],
            sight[:, :, :-1, 1:3].max(2),
            hidden[:, :, :-1, 1:2].max(2),
            stat[:, :, -1, 3:],
            stat[:, :, :-1, 3:4].max(2),
            stat[:, :, 0, 0:1] - stat[:, :, -1, 0:1],
            movement[:, :, -1, :2],
            sound[:, :, :, -2:].max(3),
            sound[:, :, :, :-2].max(3),
        ],
        axis=2,
    )
    marker = np.concatenate([t["near"], t["path"]], axis=2)
    contact = np.where(live[:, :5, None], marker[:, :5], 0).max(axis=1)
    rich = np.c_[stock, peaks(actor), contact].astype(float)
    assert np.isfinite(rich).all()
    feasible = (-a[:, None] <= NET) & (b[:, None] >= NET)
    return stock.shape[1], rich, feasible, a == b


def design(x, training):
    sample = x[training]
    return ((x - sample.mean(0)) / sample.std(0).clip(0.05)).clip(-5, 5)


def fit(x, y):
    model = LogisticRegression(C=0.05, solver="lbfgs", max_iter=1500, tol=5.0e-6)
    model.fit(x, y)
    assert model.n_iter_.max() < 1500
    return model


def estimate(x, stock, labels, winners, valid, tr, te):
    # Only pass fitting labels to this function, in training-row order.
    u = design(x, tr)
    train = u[tr]
    test = u[te]
    joint = fit(train, labels)
    p = np.zeros((len(test), len(NET)))
    p[:, joint.classes_] = joint.predict_proba(test)
    restricted = p * valid[te]
    mass = restricted.sum(1)
    assert (mass > 0).all()
    restricted /= mass[:, None]
    # The conditional model has a shared additive branch effect. Score
    # every possible margin even for classes with zero predicted mass.
    codes = design(BRANCH, np.asarray(labels, dtype=int))
    price = fit(np.c_[train, codes[labels]], winners)
    beta = price.coef_[0]
    k = train.shape[1]
    base = price.intercept_[0] + test @ beta[:k]
    offset = codes @ beta[k:]
    values = expit(base[:, None] + offset)
    np.testing.assert_allclose(
        values[:, 0], price.predict_proba(np.c_[test, np.repeat(codes[[0]], len(test), axis=0)])[:, 1], atol=1.0e-9
    )
    win = dict(
        stock=fit(train[:, :stock], winners).predict_proba(test[:, :stock])[:, 1],
        direct=fit(train, winners).predict_proba(test)[:, 1],
        add=(p * values).sum(1),
        mask=(restricted * values).sum(1),
    )
    project = np.eye(4)[CODES]
    return win, dict(add=p @ project, mask=restricted @ project), 1 - mass


def replay(t, d, s, stock, x, valid):
    r = t["r"]
    y = t["won"]
    target = np.where(t["outcome"] == 0, 0, t["margin"] + 5).astype(int)
    np.testing.assert_array_equal(CODES[target], t["outcome"])
    np.testing.assert_array_equal(NET[target], t["margin"])
    assert valid[np.arange(len(r)), target].all()
    predictions = {k: np.full(len(r), np.nan) for k in ("stock", "direct", "add", "mask")}
    final = {k: np.full((len(r), 4), np.nan) for k in ("add", "mask")}
    removed = np.full(len(r), np.nan)
    train, test = folds(d, r, s)
    assert (test.sum(0) == 1).all()
    view = d.iloc[r]
    for tr, te in zip(train, test, strict=True):
        assert not np.intersect1d(r[tr], r[te]).size
        if s != "maps":
            clubs = view.pair.str.split("|", regex=False)
            assert not set(clubs[tr].explode()) & set(clubs[te].explode())
            assert not set(view.event[tr]) & set(view.event[te])
        if s != "teams":
            assert not set(view["map"][tr]) & set(view["map"][te])
        win, end, cut = estimate(x, stock, target[tr], y[tr], valid, tr, te)
        for key, column in win.items():
            predictions[key][te] = column
        for key, column in end.items():
            final[key][te] = column
        removed[te] = cut
    # These files are opened after fitting, solely to score paired losses.
    for source in ("roster", "chain", "direct"):
        with np.load(OUT / f"teaknet-{s}-{source}-local.npz") as f:
            np.testing.assert_array_equal(t["e"], f["e"])
            p = f["pred"].astype(float)
            predictions["teak_" + source] = p[:, 0]
            if source == "chain":
                final["teak_chain"] = p[:, 22:26]
    for p in predictions.values():
        assert np.all((p >= 0) & (p <= 1))
    for p in final.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1.0e-6)
    return predictions, final, removed


def score(t, d, s, bank, final, cut, balanced, rows):
    r = t["r"]
    y = t["won"]
    end = np.eye(4)[t["outcome"]]
    scopes = dict(
        all=np.arange(len(y)), first=first(r, t["clock"], -np.arange(len(y))), balanced=np.flatnonzero(balanced)
    )
    tests = [
        ("direct", "mask"),
        ("stock", "direct"),
        ("direct", "add"),
        ("add", "mask"),
        ("teak_roster", "stock"),
        ("teak_roster", "direct"),
        ("teak_roster", "mask"),
        ("teak_chain", "direct"),
        ("teak_chain", "mask"),
        ("teak_direct", "direct"),
        ("teak_roster", "teak_chain"),
    ]
    for scope, a in scopes.items():
        paired = bootstrap(d, r[a])

        def record(task, ref, model, values, truth, a=a, scope=scope, paired=paired):
            u, v = values[ref][a], values[model][a]
            b = ((u - truth[a]) ** 2).reshape(len(a), -1).sum(1)
            m = ((v - truth[a]) ** 2).reshape(len(a), -1).sum(1)

            def ece(p):
                bins = np.minimum((p * 10).astype(int), 9)
                return abs(np.bincount(bins, weights=p - truth[a])).sum() / len(a)

            info = {}
            if task == "win":
                info = dict(
                    mean_ref=u.mean(),
                    mean=v.mean(),
                    rate=truth[a].mean(),
                    ece_ref=ece(u),
                    ece=ece(v),
                    abs_change=np.mean(abs(u - v)),
                )
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task=task,
                    ref=ref,
                    model=model,
                    n=len(a),
                    rounds=len(np.unique(r[a])),
                    base=b.mean(),
                    score=m.mean(),
                    **paired(b - m),
                    **info,
                    removed=cut[a].mean(),
                )
            )

        for ref, key in tests:
            record("win", ref, key, bank, y)
        for ref, key in [("add", "mask"), ("teak_chain", "mask")]:
            record("end", ref, key, final, end)


def main():
    with np.load(BANK) as saved:
        t = dict(saved)
    d = development()[0]
    np.testing.assert_array_equal(t["won"], (d.win.to_numpy()[t["r"]] > 0) == t["side"])
    stock, x, valid, balanced = inputs(t)
    rows = []
    for s in SPLITS:
        bank, final, cut = replay(t, d, s, stock, x, valid)
        score(t, d, s, bank, final, cut, balanced, rows)
        print(s, len(t["won"]), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "balsavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
