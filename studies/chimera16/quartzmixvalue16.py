"""Quartz Mix. Separate recursion from repeated supervision and shrinkage.

Primary strict injury round-win Brier: Peridot Core_mix versus Pool_mix.
Both average Class with a restricted conversion fitted on the same
training paths after the initial two-second count forecast. Core_mix
models stop, terminal win and next casualty then recurses. Pool_mix
repeats the round result on every visited roster and fits it directly
with the exact same input columns as each recursive component. Counts
and inferred buys stay fixed. No training against held predictions.
Each path is restricted to training series or maps exactly as Peridot.
Only friendly state, shared anonymous estimates, public information,
and hypothetical counts and buys are available for inference. Regular
covariates are held constant over generated future states. Zero
rosters terminate the recursion and can include delayed adjudication.
Observations and training transitions are correlated.

Context mix substitutes Core Class (regular training rows with a
restricted context) for the recursive component. First_mix prices
each scenario using the same path design on just the first row of
each training path. One_mix computes one transition before using
that directly fitted price. Material_mix omits count conditioning
in the added component. Full_mix instead uses all Class covariates in
the recursive model. Core_only uses recursion alone. All mixes put
equal weight on each component after marginalization.

Guard limits the recursive component to currently substantial rosters
with three or more live players each. Path_gate applies the criterion
after hypothetical counts. Smooth uses a weight proportional to the
smaller projected roster, max half at 4 or more. Flip assigns the
opposite projected states from Path_gate. Site_mix adds site access
to Core_mix. Site_class and Site_context use the same access in Core
Class alone and as an equal blend with Class. The core includes current
numbers, side, postplant indicator, time, mean HP, armor and gear.
Access is based on current friendly positions and static map routes.

Development only, same landmarks as Onyx. At each decision require
a still live round with no deaths since the injury. Different ages
are refits with overlapping data, not independent evidence. New and
Fresh_round retrospectively remove respectively overlapping episodes
and any overlapping round from the +32 sample, without any selection
based on future data during prediction. Strict excludes event, clubs
and map; Teams omits map exclusion; Maps can overlap other maps in
a series; Map_series excludes these. Series bootstrap with predictions
fixed, no correction for exploration. Trials reuse Peridot findings.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import OUT, THEM, US, VALUE, build, dataset, first, intervals, logistic
from kyanitevalue16 import basis
from onyxvalue16 import arrays, episode
from peridotvalue16 import paths, recurse
from scipy.special import expit


def project(z, tr, te, seq):
    x, public, moves, buy, fate, initial, code, end, y = z
    lhs, rhs, _, _, full = basis(x, public, moves, buy, fate, initial, code, tr, te)
    count = end[tr]
    size = 2 * np.sqrt(np.minimum(US, THEM)).astype("f")
    now = size[initial]
    q = buy[tr] * now[tr, None]

    def mean(value):
        return (value * full).sum((1, 2))

    def conversion(train, test):
        w = logistic(np.c_[train, q, VALUE[count]], y[tr])
        b = (test @ w[:-9])[:, None, None] + w[None, -9:-6, None] * now[te, None, None]
        return expit(b + VALUE @ w[-6:])

    price = conversion(lhs, rhs)
    scores = {"class": mean(price)}
    ids, branch, last, next_enemy = seq[:, tr[seq[0]]]
    local = np.cumsum(tr)[ids] - 1
    assert np.array_equal(np.flatnonzero(tr)[local], ids)
    live = (US[branch] > 0) & (THEM[branch] > 0)
    start = np.r_[True, ids[1:] != ids[:-1]]
    np.testing.assert_array_equal(ids[start], np.flatnonzero(tr))
    np.testing.assert_array_equal(branch[start], count)
    card = np.c_[VALUE, US + THEM, (US == THEM), np.abs(US - THEM), np.minimum(US, THEM) <= 2].astype("f")
    core = [0, 1, 2, 8, 10, 12, 13, 21, 22, 23]
    site = core + list(range(lhs.shape[1] - 5, lhs.shape[1]))

    def mix(value):
        return 0.5 * (scores["class"] + mean(value))

    pooled_price = None

    def solve(left, right, ablate=False):
        nonlocal pooled_price
        scale = np.maximum(size, 2)
        design = np.c_[left[local], buy[ids] * scale[branch, None], card[branch]]

        def fit(mask, target):
            w = logistic(design[mask], target[mask].astype("f"))
            n = len(w) - card.shape[1]
            return expit((right @ w[: n - 3])[:, None, None] + w[None, n - 3 : n, None] * scale + card @ w[n:])

        stop = fit(live, last)
        settle = fit(last > 0, y[ids])
        edge = fit(last == 0, next_enemy)
        if ablate:
            pooled = fit(np.ones_like(live), y[ids])
            pooled_price = pooled
            immediate = fit(start, y[ids])
            one = settle.copy()
            for k in np.flatnonzero((US > 0) & (THEM > 0)):
                after = edge[:, :, k] * immediate[:, :, k - 1] + (1 - edge[:, :, k]) * immediate[:, :, k - 6]
                one[:, :, k] = stop[:, :, k] * settle[:, :, k] + (1 - stop[:, :, k]) * after
            scores["first_mix"] = mix(immediate)
            scores["one_mix"] = mix(one)
            scores["pool_mix"] = mix(pooled)
        return stop, settle, edge

    core_steps = solve(lhs[:, core], rhs[:, core], True)
    roll = recurse(*core_steps)
    scores["core_only"] = mean(roll)
    scores["core_mix"] = mix(roll)
    scores["full_mix"] = mix(recurse(*solve(lhs, rhs)))
    site_steps = solve(lhs[:, site], rhs[:, site])
    scores["site_mix"] = mix(recurse(*site_steps))
    for k, part in enumerate(("stop", "settle", "next")):
        test = list(core_steps)
        test[k] = site_steps[k]
        scores["site_" + part] = mix(recurse(*test))
    scores["context_mix"] = mix(conversion(lhs[:, core], rhs[:, core]))
    site_state = conversion(lhs[:, site], rhs[:, site])
    scores["site_class"] = mean(site_state)
    scores["site_context"] = mix(site_state)
    direct = logistic(np.c_[lhs[:, core], q], y[tr])
    pred = expit((rhs[:, core] @ direct[:-3])[:, None] + direct[None, -3:] * now[te, None])
    scores["material_mix"] = mix(pred[:, :, None])
    minimum = np.minimum(US, THEM)
    scores["guard"] = np.where(minimum[initial[te]] >= 3, scores["core_mix"], scores["class"])
    scores["path_gate"] = mix(np.where(minimum >= 3, roll, price))
    scores["flip"] = mix(np.where(minimum < 3, roll, price))
    scores["smooth"] = mix(price + (roll - price) * np.minimum(minimum / 4, 1))
    scores["hybrid"] = mix(np.where(minimum >= 3, roll, site_state))
    # Exploratory after Pool_mix performed well on thin-side observations.
    scores["pool_gate"] = mix(np.where(minimum >= 3, roll, pooled_price))
    scores["pool_current"] = np.where(minimum[initial[te]] >= 3, scores["core_mix"], scores["pool_mix"])
    scores["backward"] = mix(np.where(minimum < 3, roll, site_state))
    return scores


def score(age, s, t, scope, idx, bank, rows):
    table = t["frame"].iloc[idx].reset_index(drop=True)
    y = t["win"][idx].astype(float)
    w = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(t["r"][idx], return_inverse=True, return_counts=True)
        w = 1 / n[inv]
    w = w / w.sum()
    pairs = [("pool_mix", "core_mix"), ("class", "core_mix"), ("class", "hybrid")]
    if scope in ("all", "thin", "first", "fresh_round"):
        pairs.extend([("class", "pool_gate"), ("core_mix", "pool_gate"), ("core_mix", "pool_current")])
    if scope in ("all", "thin", "first", "fresh_round") and s == "strict":
        pairs.extend(
            [
                ("context_mix", "core_mix"),
                ("class", "site_mix"),
                ("class", "site_context"),
                ("class", "smooth"),
                ("core_mix", "smooth"),
                ("core_mix", "hybrid"),
                ("site_context", "hybrid"),
            ]
        )
    if scope == "all":
        pairs.extend([(p, "core_mix") for p in ["material_mix", "core_only", "first_mix", "one_mix", "full_mix"]])
        pairs.extend(
            [("class", "path_gate"), ("backward", "hybrid"), ("class", "site_mix")]
            if s != "strict"
            else [("class", "path_gate"), ("backward", "hybrid")]
        )
        pairs.extend([("core_mix", "site_" + p) for p in ("stop", "settle", "next")])
        pairs.extend(
            [
                ("site_context", "site_mix"),
                ("class", "site_class"),
                ("class", "guard"),
                ("flip", "path_gate"),
                ("core_mix", "path_gate"),
            ]
        )
    losses = {}
    for key, q in bank.items():
        p = q[idx]
        b = (p - y) ** 2
        log = -np.log(np.where(y, p, 1 - p).clip(1e-8))
        ece = abs(np.bincount(np.minimum(9, (10 * p).astype(int)), w * (y - p))).sum()
        losses[key] = b, log, ece

    def diff(k):
        return np.column_stack([losses[a][k] - losses[b][k] for a, b in pairs])

    ci = intervals(table, w, diff(0))
    for j, (a, b) in enumerate(pairs):
        rows.append(
            dict(
                age=age,
                split=s,
                scope=scope,
                ref=a,
                model=b,
                n=len(y),
                series=table.series.nunique(),
                rounds=len(np.unique(t["r"][idx])),
                base=w @ losses[a][0],
                brier=w @ losses[b][0],
                gain=w @ diff(0)[:, j],
                low=ci["series_low"][j],
                high=ci["series_high"][j],
                up=ci["series_up"][j],
                omit=ci["series_omit_min"][j],
                logloss=w @ losses[b][1],
                log_gain=w @ diff(1)[:, j],
                ece=losses[b][2],
                ref_ece=losses[a][2],
                rate=w @ y,
                mean=w @ bank[b][idx],
            )
        )


def main():
    data = dataset()
    grid = {age: build(data, age) for age in (0, 16, 32)}
    rows = []
    for age, t in grid.items():
        z = arrays(data, t, age)
        seq = paths(t, z[-2], data[-1])
        series = t["frame"].series.to_numpy()
        ids = series[np.unique(t["group"], return_index=True)[1]]
        t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
        n, m = z[0][:, :2].T
        idx = np.arange(len(n))
        one = first(t["r"] * 2 + t["side"], t["tick"], idx * 0, n > 0)
        masks = dict(
            all=idx,
            first=one,
            equal_round=idx,
            thin=idx[np.minimum(n, m) <= 2],
            full=idx[(n == 5) & (m == 5)],
            equal=idx[n == m],
            ahead=idx[n > m],
            behind=idx[n < m],
            solo=idx[m == 1],
        )
        if age < 32:
            masks.update(new=idx[~episode(t).isin(episode(grid[32]))], fresh_round=idx[~np.isin(t["r"], grid[32]["r"])])
        for s, folds in t["folds"].items():
            output = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                cover[te] += 1
                preds = project(z, tr, te, seq)
                for key, val in preds.items():
                    output.setdefault(key, np.zeros(len(te)))[te] = val
            assert (cover == 1).all()
            losses = {k: round(float(np.mean((v - z[-1]) ** 2)), 8) for k, v in output.items()}
            print(age, s, losses, flush=True)
            if s == "strict":
                assert abs(losses["class"] - {0: 0.16558770, 16: 0.16312957, 32: 0.16570694}[age]) < 1e-6
                assert abs(losses["core_mix"] - {0: 0.16475621, 16: 0.16261416, 32: 0.16476869}[age]) < 1e-6
            for scope, ix in masks.items():
                if s == "strict" or scope in ("all", "first", "fresh_round", "thin"):
                    score(age, s, t, scope, ix, output, rows)
    pd.DataFrame(rows).to_csv(OUT / "quartzmixvalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
