"""Laurel. History of pair conversion before a spectator pause.

Primary fixed before scoring: strict equal-pause T-win Brier, Joint vs
Base. Base = Jarrah Simple plus freeze gear, prior score, buy and win
trends. Use all 24,968 Iroko preplant development clocks. Each outer fold
rebuilds its predictors without forecasts, parameters or standardization
from the other folds. Earlier completed rounds of a held demo are legal
online information within that demo. The held series overlap extensive
prior work. No reserve, inference of awareness, or causal interpretation.

In each completed round, for each opposing pair dealing positive gun HP,
measure first damage direction (ties split) and HP margin over the
following 96 ticks including the first tick. All logged opposing gun HP
is eligible through the official round end. An exchange need not mean a
face-to-face fight. Regress both responses on an intercept (T orientation),
the players' and teams' freeze gear, and premium rifle flags using training
pairs only. Credit each participant with their signed residuals. Carry the
sums across rounds within a demo, following players across side changes.
Divide each player's totals by their prior pair count plus eight.

Joint adds two T-minus-CT differences of whole-team mean residuals and
two differences in current live-roster deviations from those means.
Team omits live-roster deviations. Rotate assigns one teammate's history
to the next teammate and preserves team means. Lag excludes the latest
completed round. All models use the Jarrah logistic ridge penalty of 100,
with separate fitting in each outer training set. Only after fitting,
transfer the held Joint minus Base logit adjustment to Rowan Credit.
Strict excludes the current map, both teams and event. Teams allows map
overlap. Maps can share series. Review balances series, round and pause.
Positive gain = Brier reduction. Bootstrap intervals resample series at
fixed predictions and exclude uncertainty from refits and development
selection. Controls and multiple scopes are secondary.

After the primary test, diagnose first gun damage direction separately.
Given two opponents will exchange positive gun HP without an initial
tie, does personal history predict which player lands the first hit?
Use only freeze-end equipment and earlier-round history. Gear is the
same equipment block as for pair residuals. Team adds both historical
mean contrasts. Pair adds the difference of each participant's personal
deviation from their own team mean. Same penalty and controls as above.
Fit and score once per pair and round without repeating over clocks.
The realized pair is an outcome condition, never a real-time alert.
"""

import numpy as np
import pandas as pd
from aldernet16 import SPLITS, folds
from balsavalue16 import design
from birchflow16 import load
from history16 import OUT, development
from irokobank16 import BANK
from jarrahvalue16 import logistic, odds
from order16 import weights
from reefgrid16 import read as roster
from scipy.special import expit
from sumacbuy16 import evaluate
from sumaccal16 import stream


def prepare(d):
    with np.load(BANK) as t:
        r = t["r"]
        live = t["live"]
        simple = t["roster"].astype(float)
        y = t["won"].astype(float)
    assert len(r) == len(np.unique(r)) == 24968
    f = d.iloc[r].reset_index(drop=True)
    g = stream(f, live)
    first = g["first"]
    a = g["group"]
    n = len(first)
    rd = f["round"].to_numpy()[first]
    frame = f.iloc[first].reset_index(drop=True)
    np.testing.assert_array_equal(y, f.win.to_numpy())
    np.testing.assert_array_equal(y, y[first][a])
    player = roster()[r]
    order = player[first]
    np.testing.assert_array_equal(player, order[a])
    np.testing.assert_array_equal(np.sort(order, axis=1), np.tile(np.arange(10), (n, 1)))
    assert ((order[:, :5] // 5) == (order[:, :1] // 5)).all()
    demo = frame.groupby(["series", "demo"], sort=False).ngroup().to_numpy()
    assert (np.diff(demo) >= 0).all()
    np.testing.assert_array_equal(rd, np.arange(n) - np.unique(demo, return_index=True)[1][demo] + 1)
    prior = np.arange(n) - rd + 1
    ori = 1.0 - 2.0 * (order[:, 0] // 5)
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r[first], 0].astype(float)
    gear = freeze[:, :, 2] / 5000
    armed = freeze[:, :, 12:16].sum(2) > 0
    sidegear = gear.reshape(n, 2, 5).mean(2)
    buy = sidegear[:, 0] - sidegear[:, 1]
    results = 2 * y[first] - 1

    def past(v, width=None):
        c = np.r_[0.0, np.cumsum(v * ori)]
        begin = prior if width is None else np.maximum(prior, np.arange(n) - width)
        return (c[:-1] - c[begin]) * ori

    score = past(results)
    assert (abs(score) <= rd - 1).all()
    trend = np.c_[
        sidegear, buy, buy**2, score, rd, rd >= 13, past(results, 4), past(buy, 4), past(buy) / np.maximum(1, rd - 1)
    ]
    base = np.c_[simple, trend[a]]
    return dict(
        r=r,
        f=f,
        g=g,
        y=y,
        gear=gear,
        armed=armed,
        sidegear=sidegear,
        order=order,
        live=live,
        simple=simple,
        base=base,
        frame=frame,
        demo=demo,
        rd=rd,
        prior=prior,
    )


def encounters(d, z):
    frame = z["frame"]
    n = len(frame)
    refs = d.groupby(["series", "demo", "round"]).indices
    ids = pd.Index([min(refs[k]) for k in frame[["series", "demo", "round"]].itertuples(index=False, name=None)])
    assert ids.is_unique and len(ids) == len(refs)
    with np.load(OUT / "popfire-local.npz") as t:
        e = t["events"]
    _, _, i, j, gun, kind, amount = e.T
    ok = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 0) & (gun == 1) & (amount > 0)
    key, t, i, j, _, _, amount = e[ok].T
    row = ids.get_indexer(key)
    assert (row >= 0).all()
    team = i >= 5
    pair = (row, np.minimum(i, j), np.maximum(i, j) - 5)
    first = np.full((n, 5, 5, 2), np.inf)
    np.minimum.at(first, (*pair, team.astype(int)), t)
    onset = first.min(3)
    margin = np.zeros_like(onset)
    timely = t - onset[pair] <= 96
    np.add.at(margin, pair, np.where(team, -1.0, 1.0) * timely * amount / 100)
    h, p, q = np.where(np.isfinite(onset))
    a, b = first[h, p, q].T
    goal = np.c_[np.sign(b - a) * 0.5 + 0.5, margin[h, p, q]]
    q = q + 5
    gear = z["gear"]
    armed = z["armed"]
    x = np.c_[np.ones(len(h)), gear[h, p], gear[h, q], armed[h, p], armed[h, q], z["sidegear"][h]]
    assert np.isfinite(goal).all()
    print("Pairs, ties, demos", len(h), (a == b).sum(), frame.groupby(["series", "demo"]).ngroups, flush=True)
    return h, p, q, x, goal


def memory(z, enc, train, check):
    h, p, q, x, goal = enc
    g = z["g"]
    a = g["group"]
    use = train[g["first"]][h]
    fit = x[use]
    reg = np.diag(np.r_[0.0, np.full(x.shape[1] - 1, 4.0)])
    coefs = np.linalg.solve(fit.T @ fit + reg, fit.T @ goal[use])
    resid = goal - x @ coefs
    order = z["order"]
    n = len(order)
    raw = np.zeros((n, 10, 3))
    for slot, sign in ((p, 1.0), (q, -1.0)):
        np.add.at(raw, (h, order[h, slot]), np.c_[np.ones(len(h)), sign * resid])
    c = np.concatenate((np.zeros((1, 10, 3)), raw.cumsum(0)), axis=0)
    prior = z["prior"]

    def history(lag):
        k = np.maximum(prior, np.arange(n) - lag)
        sums = c[k] - c[prior]
        assert (sums[z["rd"] <= 1 + lag] == 0).all()
        previous = sums[np.arange(n)[:, None], order]
        return previous[:, :, 1:] / (8.0 + previous[:, :, :1])

    values = history(0)
    lagged = history(1)
    if check:
        # Independent chronological scan, in stable anonymous roster order.
        scratch = np.zeros((10, 3))
        delayed = scratch.copy()
        for k in range(n):
            if z["rd"][k] == 1:
                scratch.fill(0.0)
                delayed.fill(0.0)
            for state, v in [(scratch, values), (delayed, lagged)]:
                adjusted = state[order[k]]
                np.testing.assert_allclose(v[k], adjusted[:, :2] / (8 + adjusted[:, 2:]), atol=1e-10)
            delayed = scratch.copy()
            scratch += raw[k][:, [1, 2, 0]]

    def terms(mem, swap=False):
        scores = mem.reshape(n, 2, 5, 2)
        avg = scores.mean(2)
        if swap:
            scores = np.roll(scores, 1, axis=2)
        centered = scores - avg[:, :, None]
        alive = z["live"].reshape(len(a), 2, 5, 1)
        delta = (centered[a] * alive).sum(2) / alive.sum(2)
        delta[alive.sum(2)[:, :, 0] == 5] = 0.0
        return 10 * np.c_[(avg[:, 0] - avg[:, 1])[a], delta[:, 0] - delta[:, 1]]

    joint = terms(values)
    rotate = terms(values, True)
    np.testing.assert_array_equal(joint[:, :2], rotate[:, :2])
    clocks = dict(base=joint[:, :0], joint=joint, team=joint[:, :2], rotate=rotate, lag=terms(lagged))

    def skill(v, swap=False):
        side = v.reshape(n, 2, 5, 2)
        mean = side.mean(2)
        own = mean[h, 0] - mean[h, 1]
        if swap:
            v = np.roll(side, 1, axis=2).reshape(n, 10, 2)
        return 10 * np.c_[own, v[h, p] - v[h, q] - own]

    actual = skill(values)
    pairs = dict(gear=actual[:, :0], team=actual[:, :2], pair=actual, rotate=skill(values, True), lag=skill(lagged))
    return clocks, pairs


def forecast(d, z, enc, s):
    r = z["r"]
    tr, te = folds(d, r, s)
    first = z["g"]["first"]
    idx = z["g"]["group"]
    demo = z["demo"]
    bank = {}
    h, _, _, gear, goals = enc
    direction = goals[:, 0]
    eligible = direction != 0.5
    pairbank = {}
    for fold, (train, test) in enumerate(zip(tr, te, strict=True)):
        assert not np.intersect1d(demo[train[first]], demo[test[first]]).size
        for m in (train, test):
            np.testing.assert_array_equal(m, m[first][idx])
        history, pairs = memory(z, enc, train, fold == 0)
        fit = train[first][h] & eligible
        use = test[first][h] & eligible
        freeze = design(gear[:, 1:], fit)
        for name, extra in pairs.items():
            u = np.c_[freeze, design(extra, fit)] if extra.shape[1] else freeze
            b = logistic(u[fit], u[fit, :0], direction[fit])
            pairbank.setdefault(name, np.full(len(h), np.nan))[use] = expit(u[use] @ b[1:] + b[0])
        x = design(z["base"], train)
        y = z["y"][train]
        empty = x[train, :0]
        for key, extra in history.items():
            u = np.c_[x, design(extra, train)] if extra.shape[1] else x
            b = logistic(u[train], empty, y)
            bank.setdefault(key, np.full(len(r), np.nan))[test] = expit(u[test] @ b[1:] + b[0])
    assert all(np.isfinite(v).all() for v in bank.values())
    bank["simple"] = load(f"jarrahvalue-{s}", r, "simple_direct")[0]
    assert all(np.array_equal(np.isfinite(v), eligible) for v in pairbank.values())
    return bank, (
        z["frame"].iloc[h[eligible]].reset_index(drop=True),
        direction[eligible],
        {k: v[eligible] for k, v in pairbank.items()},
    )


def assess(rows, z, bank, s):
    f = z["f"]
    g = z["g"]
    live = z["live"]
    y = z["y"]
    cohorts = dict(
        all=np.arange(len(f)),
        entry=g["first"],
        full=np.flatnonzero(live.all(1)),
        depleted=np.flatnonzero(g["thin"]),
        later=np.flatnonzero(f["round"] >= 5),
    )
    for policy in ("clock", "review"):
        forecasts = bank.copy()
        tests = [
            ("base", "joint"),
            ("simple", "base"),
            ("simple", "joint"),
            ("base", "team"),
            ("team", "joint"),
            ("rotate", "joint"),
            ("lag", "joint"),
        ]
        if s == "strict":
            credit = load(f"rowanblend-{s}-{policy}", z["r"], "credit")[0]
            forecasts["credit"] = credit
            forecasts["transfer"] = expit(odds(credit) + odds(bank["joint"]) - odds(bank["base"]))
            tests.append(("credit", "transfer"))
        for name, ix in cohorts.items():
            if name != "all" and (policy != "clock" or s != "strict"):
                continue
            frame = f.iloc[ix].reset_index(drop=True)
            w = weights(frame) if policy == "review" else np.ones(len(frame))
            evaluate(rows, s, policy, name, frame, y[ix], {k: v[ix] for k, v in forecasts.items()}, tests, w)
            for rec in rows[-len(tests) :]:
                delta = forecasts[rec["model"]][ix] - forecasts[rec["ref"]][ix]
                rec["rms"] = np.sqrt(np.average(delta**2, weights=w))
                if policy == "clock" and (name == "all" or (rec["model"] == "joint" and rec["ref"] == "base")):
                    print(
                        s,
                        name,
                        rec["ref"],
                        rec["model"],
                        *(round(rec[k], 7) for k in ("base", "score", "gain", "low", "high", "rms")),
                        flush=True,
                    )


def main():
    d = development()[0]
    z = prepare(d)
    enc = encounters(d, z)
    rows = []
    for s in SPLITS:
        out, pairs = forecast(d, z, enc, s)
        assess(rows, z, out, s)
        f, y, b = pairs
        checks = [("gear", "team"), ("gear", "pair"), ("team", "pair"), ("rotate", "pair"), ("lag", "pair")]
        evaluate(rows, s, "pair", "no_tie", f, y, b, checks, np.ones(len(y)), task="first_hp")
        for rec in rows[-len(checks) :]:
            print(
                s,
                "contact",
                rec["ref"],
                rec["model"],
                *(round(rec[k], 7) for k in ("base", "score", "gain", "low", "high")),
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "laurelvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
