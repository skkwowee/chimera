"""Onyx. Does purchase scaling at +32 transfer to earlier injury clocks?

Frozen Nephrite Class recipe. Primary at impact: strict held friendly
round-win Brier versus Updated. Also refit independently at +16.
Reproduce +32 strict scores as an implementation check. No pooling
across ages or training on other held predictions. Every fit keeps
the Malachite body, public information, anonymous sight and sound,
inferred purchase and full two-second casualty distribution. Given
a possible opposing freeze buy and scenario for remaining numbers,
Updated learns the win price with purchase terms 4*onehot. Class
replaces 4 with twice the square root of the smaller team size at
the decision. Integrate across purchases and counts after sigmoid.
No opponent loadout, hidden position or attacker identity is input.
Use observed buy and counts as training labels only. Estimated sound
and sight are shared observer proxies, never verified perception.

Every eligible wound stays in scope regardless of later events.
Evaluate clocks and predict outcomes independently at each age.
The following retrospective scoring partitions do not enter the
forecasts: Repeat matches the exact injured player, round and tick
among +32 episodes. New is the complement, including wounds in the
same round. Fresh_round omits all rounds present at +32 irrespective
of side. New_shared isolates the remainder. At impact New16 excludes
all episodes present even at +16. Early eliminations can dominate
these groups. First per side-round and equal-round summaries reduce
reweighting by injury density. None of the transfer slices represents
independent confirmation; series, teams and clocks recur.

Exploratory diagnostics on Strict only. Reach is a separate logistic
prediction of matching a +32 clock trained on legal training rows with
present ledger and movement/cue summaries. Overlap weights observed
Repeat records by 1-Reach and New records by Reach. Selection rows
compare Repeat minus New Brier gain with separate normalization and
paired bootstrap. Restricting to shared predictors cannot account for
actual unseen outcomes or unmeasured differences. Loss groups split
New by first death through impact +32. Other includes ties and early
ends. All such weights and labels are used after forecasts only.

Buy_error is summed squared error for inferred purchase mass. The
buy_check rows score the observed purchase branch post hoc rather
than averaging over hypothetical buy tiers. This is an infeasible
sensitivity check to isolate uncertainty in the inferred buy. No
held purchase, loss or overlap label informs a win prediction.

Thin means either side <=2 alive. Full denotes 5v5. Solo is one rival.
The injured always has a living teammate. Check sides, clock and
equipment as sources of variation. Center removes the common intercept
from the three hypothetical purchase terms. Min_only retains original
purchase scaling and adds the corresponding common intercept. Fixed
matches the training root mean square scale. Reverse increases buy
weight in small teams. Time attenuates late. Coupled_class uses the
smaller hypothetical surviving roster instead. Resample series at
fixed predictions, no selection correction. Strict excludes both
clubs, event and map. Teams excludes clubs and event. Maps allows
other maps of the same series. Map_series also excludes these series.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import OUT, THEM, US, VALUE, build, dataset, events, first, intervals, logistic, survivors
from kyanitevalue16 import basis
from malachitevalue16 import body, sense
from scipy.special import expit


def observations(t, age):
    out = {}
    for name, fields in [
        ("garnetsense", ("notes",)),
        ("kyanitebank", ("strips", "drift")),
        ("labradoritebank", ("pulses",)),
    ]:
        with np.load(OUT / f"{name}-local.npz") as f:
            idx = pd.MultiIndex.from_arrays([f[k] for k in ("r", "tick", "v", "age")])
            key = pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")] + [np.full(len(t["r"]), age)])
            loc = idx.get_indexer(key)
            assert loc.min() >= 0
            for k in fields:
                out[k] = f[k][loc]
    return out


def arrays(data, t, age):
    x, public, m, buy = body(t, data[0], age)
    view, sound = sense(t, observations(t, age))
    moves = np.c_[m, view, sound]
    fate, _ = events(t, data[-1])
    code, end = survivors(t, data[-1], fate)
    initial = ((t["size"] + 1) * 6 + t["other"]).astype(int)
    np.testing.assert_array_equal(x[:, 0], US[initial])
    np.testing.assert_array_equal(x[:, 1], THEM[initial])
    return x, public, moves, buy, fate, initial, code, end, t["win"].astype("f")


def project(z, tr, te, observed):
    x, public, moves, buy, fate, initial, code, end, y = z
    lhs, rhs, a, v, full = basis(x, public, moves, buy, fate, initial, code, tr, te)
    counts = end[tr]
    q = buy[tr]
    size = 2 * np.sqrt(np.minimum(x[:, 0], x[:, 1]))
    rms = np.sqrt((size[tr] ** 2).mean())
    elapsed = 4 - 2 * x[:, 11].clip(0, 115) / 115
    estimates = {}
    diagnostic = {}
    purchase = full.sum(2)
    diagnostic["buy_error"] = ((purchase - buy[te]) ** 2).sum(1)
    if observed is not None:
        diagnostic["reach"] = expit(v @ logistic(a, observed[tr].astype("f")))

    def fit(train):
        return logistic(np.c_[lhs, train, VALUE[counts]].astype("f"), y[tr])

    def value(w, eta, tag=""):
        score = (rhs @ w[: lhs.shape[1]])[:, None, None] + eta + VALUE @ w[-6:]
        each = (full * expit(score)).sum(2)
        if tag in ("class", "updated"):
            selected = buy[te].argmax(1)
            p = purchase[np.arange(len(v)), selected]
            assert (p > 0).all()
            diagnostic[tag] = each[np.arange(len(v)), selected] / p
        return each.sum(1)

    for key, train, test in [
        ("updated", 4.0, 4.0),
        ("class", size[tr, None], size[te, None, None]),
        ("fixed", rms, rms),
        ("reverse", 8 - size[tr, None], 8 - size[te, None, None]),
        ("time", elapsed[tr, None], elapsed[te, None, None]),
        (
            "coupled_class",
            2 * np.sqrt(np.minimum(US, THEM))[counts, None],
            2 * np.sqrt(np.minimum(US, THEM))[None, None, :],
        ),
    ]:
        w = fit(q * train)
        estimates[key] = value(w, w[None, -9:-6, None] * test, key)
    w = fit((q - 1 / 3) * size[tr, None])
    estimates["center"] = value(w, ((np.eye(3) - 1 / 3) @ w[-9:-6])[None, :, None] * size[te, None, None])
    w = fit(np.c_[q * 4, size[tr] / np.sqrt(3)])
    estimates["min_only"] = value(w, 4 * w[None, -10:-7, None] + size[te, None, None] * w[-7] / np.sqrt(3))
    return estimates, diagnostic


def episode(t):
    return pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")])


def masks(t, other, x):
    row = t["r"]
    side = t["side"]
    seen = episode(t).isin(episode(other[32]))
    repeat = np.isin(row, other[32]["r"])
    assert not np.any(seen & ~repeat)
    n, m = x[:, :2].T
    thin = np.minimum(n, m) <= 2
    fresh = ~repeat
    early = x[:, 11] < 45
    balanced = n == m
    yes = np.ones(len(row), bool)
    one = first(row * 2 + side, t["tick"], np.zeros(len(row)), yes)
    first_mask = np.zeros_like(yes)
    first_mask[one] = True
    result = dict(
        all=yes,
        equal_round=yes,
        first=first_mask,
        later=~first_mask,
        thin=thin,
        full=(n == 5) & (m == 5),
        thick=~thin,
        solo=m == 1,
        thin_no_solo=thin & (m > 1),
        early_thin=early & thin,
        late_thin=~early & thin,
        equal=balanced,
        T=side == 0,
        CT=side == 1,
        early=early,
        late=~early,
        low=x[:, 22] < 0.75,
        high=x[:, 22] >= 0.75,
    )
    if t["age"] < 32:
        result.update(
            repeat=seen,
            new=~seen,
            fresh_round=fresh,
            new_shared=~seen & repeat,
            new_thin=~seen & thin,
            new_thick=~seen & ~thin,
            fresh_thin=fresh & thin,
            fresh_thick=fresh & ~thin,
            first_fresh=first_mask & fresh,
        )
    if not t["age"]:
        result["new16"] = ~episode(t).isin(episode(other[16]))
    return result


def audit(raw, t, observed, mask):
    """First subsequent casualty through +32, for attribution only."""
    dead = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    l, r = np.searchsorted(dead[:, 0], [t["r"], t["r"] + 1])
    who = np.full(len(l), "none", dtype="<U8")
    for i in np.flatnonzero(~observed):
        events = dead[l[i] : r[i]]
        dt = events[:, 1] - t["tick"][i]
        k = (dt > t["age"]) & (dt <= 32)
        if not k.any():
            continue
        person = events[dt == dt[k].min(), 3]
        if len(person) > 1:
            who[i] = "tie"
        elif person[0] == t["v"][i]:
            who[i] = "victim"
        elif person[0] == t["k"][i]:
            who[i] = "attacker"
        elif person[0] // 5 == t["side"][i]:
            who[i] = "ally"
        else:
            who[i] = "rival"
    for key in ("victim", "attacker", "ally", "rival"):
        mask["loss_" + key] = who == key
    mask["loss_other"] = (~observed) & np.isin(who, ["tie", "none"])
    print("first losses", np.unique(who[~observed], return_counts=True), flush=True)


def balance(t, age, pred, d, scopes, rows):
    """Retrospective selection sensitivity with series uncertainty."""
    n = len(t["r"])
    repeat = scopes["repeat"]
    prob = d["reach"]
    delta = (pred["updated"] - t["win"]) ** 2 - (pred["class"] - t["win"]) ** 2
    groups = t["frame"].series.to_numpy()
    for scope, mask in [("all", np.ones(n, bool)), ("thin", scopes["thin"]), ("thick", scopes["thick"])]:
        for name, w in [("raw", np.ones(n)), ("overlap", np.where(repeat, 1 - prob, prob))]:
            a = w * mask * repeat
            b = w * mask * ~repeat
            a = a / a.sum()
            b = b / b.sum()
            # Paired whole-series bootstrap with each arm self-normalized.
            _, code = np.unique(groups, return_inverse=True)
            rng = np.random.default_rng(16)
            m = code.max() + 1
            draw = rng.multinomial(m, np.ones(m) / m, size=10000)

            def avg(weight, draw=draw, code=code):
                den = draw @ np.bincount(code, weight)
                assert (den > 0).all()
                return (draw @ np.bincount(code, weight * delta)) / den

            lo, hi = np.quantile(avg(a) - avg(b), [0.025, 0.975])
            rows.append(
                dict(
                    age=age,
                    split="strict",
                    scope=scope,
                    ref="new",
                    model="repeat",
                    n=mask.sum(),
                    task=name + "_selection",
                    gain=(a - b) @ delta,
                    low=lo,
                    high=hi,
                    repeat_gain=a @ delta,
                    new_gain=b @ delta,
                    repeat_ess=1 / (a @ a),
                    new_ess=1 / (b @ b),
                    repeat_propensity=a @ prob,
                    new_propensity=b @ prob,
                )
            )


def score(t, s, scope, mask, pred, rows, diagnostic):
    idx = np.flatnonzero(mask)
    assert len(idx) > 0
    frame = t["frame"].iloc[idx].reset_index(drop=True)
    group = t["r"][idx]
    weight = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(group, return_inverse=True, return_counts=True)
        weight = 1 / n[inv]
    weight /= weight.sum()
    target = t["win"][idx].astype(float)
    tests = [("updated", "class")]
    if scope in ("all", "thin", "new", "fresh_round"):
        tests.extend([("updated", k) for k in pred if k not in ("class", "updated")])
        tests.extend([(k, "class") for k in ("fixed", "min_only", "time")])

    def metrics(k):
        y = pred[k][idx]
        b = (y - target) ** 2
        l = -np.log(np.where(target > 0, y, 1 - y).clip(1e-9))
        cell = np.minimum((10 * y).astype(int), 9)
        ece = abs(np.bincount(cell, weight * (target - y))).sum()
        return b, l, ece

    vals = {k: metrics(k) for k in pred}
    ci = intervals(frame, weight, np.column_stack([vals[a][0] - vals[b][0] for a, b in tests]))
    for i, (a, b) in enumerate(tests):
        rows.append(
            dict(
                task="win",
                age=t["age"],
                split=s,
                scope=scope,
                ref=a,
                model=b,
                n=len(idx),
                rounds=len(np.unique(group)),
                series=frame.series.nunique(),
                base=weight @ vals[a][0],
                brier=weight @ vals[b][0],
                gain=weight @ (vals[a][0] - vals[b][0]),
                low=ci["series_low"][i],
                high=ci["series_high"][i],
                up=ci["series_up"][i],
                omit=ci["series_omit_min"][i],
                logloss=weight @ vals[b][1],
                log_gain=weight @ (vals[a][1] - vals[b][1]),
                ece=vals[b][2],
                ref_ece=vals[a][2],
                rate=weight @ target,
                mean=weight @ pred[b][idx],
                buy_error=weight @ diagnostic["buy_error"][idx],
            )
        )
    if s == "strict":
        losses = [(diagnostic[k][idx] - target) ** 2 for k in ("updated", "class")]
        change = losses[0] - losses[1]
        bound = intervals(frame, weight, change[:, None])
        rows.append(
            dict(
                task="buy_check",
                age=t["age"],
                split=s,
                scope=scope,
                ref="updated",
                model="class",
                n=len(idx),
                rounds=len(np.unique(group)),
                series=frame.series.nunique(),
                base=weight @ losses[0],
                brier=weight @ losses[1],
                gain=weight @ change,
                low=bound["series_low"][0],
                high=bound["series_high"][0],
            )
        )


def main():
    data = dataset()
    grid = {k: build(data, k) for k in (0, 16, 32)}
    rows = []
    for age in (32, 0, 16):
        t = grid[age]
        z = arrays(data, t, age)
        scopes = masks(t, grid, z[0])
        if age < 32:
            audit(data[-1], t, scopes["repeat"], scopes)
        series = t["frame"].series.to_numpy()
        ids = series[np.unique(t["group"], return_index=True)[1]]
        t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
        for s, folds in t["folds"].items():
            if age == 32 and s != "strict":
                continue
            output = {}
            diag = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                cover[te] += 1
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                bank, check = project(z, tr, te, scopes.get("repeat") if s == "strict" else None)
                for k, v in check.items():
                    diag.setdefault(k, np.zeros(len(series)))[te] = v
                for k, v in bank.items():
                    output.setdefault(k, np.zeros(len(series)))[te] = v
            assert (cover == 1).all()
            brier = {k: round(float(np.mean((v - t["win"]) ** 2)), 8) for k, v in output.items()}
            print(age, s, brier, flush=True)
            if age == 32:
                assert abs(brier["updated"] - 0.16603144) < 1e-6
                assert abs(brier["class"] - 0.16570694) < 1e-6
            for name, mask in scopes.items():
                if mask.sum() >= 30 and (
                    s == "strict" or name in ("all", "first", "equal_round", "thin", "new", "fresh_round")
                ):
                    score(t, s, name, mask, output, rows, diag)
            if age < 32 and s == "strict":
                balance(t, age, output, diag, scopes, rows)
    pd.DataFrame(rows).to_csv(OUT / "onyxvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
