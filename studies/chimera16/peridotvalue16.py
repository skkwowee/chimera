"""Peridot. Recursive continuation prices beyond two-second casualty counts.

Primary strict impact friendly win Brier: Half vs Onyx Class. Keep
the same anonymous sight/sound estimates, friendly telemetry, public
context, purchase probabilities and joint two-second casualty model.
Test a 50:50 average of the original win price and a recursion over
subsequent casualties. Infer three probabilities given current features,
a hypothetical opposing purchase and hypothetical remaining players:
stop (no further death), winning if play stops here, and an opponent
rather than friendly next loss if play continues. Price all count
pairs from 0v0 up to 5v5 by backward induction. At a zero roster
always stop and evaluate win, allowing e.g. a delayed explosion.
Average over the actual held forecast distribution, not the outcome.
No future facts enter prediction. No training on held predictions.

Training only uses actual paths after the two-second mark, including
short rounds and all causes. Stop a path on the first zero roster
or the end of the recorded deaths. Retain the observed round outcome.
For tied death ticks use a seeded random permutation. Frozen information
except the generated counts is an approximation; this approach ignores
later actions, unobserved economy changes, elapsed future time and
unmeasured intent. Repeated supervision rows are correlated.
Core restricts the price context to roster, side, time and mean health
and equipment. Full uses Class context. Static retains the full context
without refreshed purchase scaling along the path. Race ignores
early stopping. Fair ignores advantage in who falls next. Direct is
the same full state logistic price without any casualty conditioning.
Only recorded public/estimated cues available to the friendly side are
predictors as in Malachite. Current purchase labels are training only.

Development clocks overlap. Refit ages separately. No later-eligibility
filter. Fresh_round is only a retrospective evaluation excluding every
round with any +32 case. Thin means either roster <=2. Strict excludes
event, teams and map; Teams excludes event and teams; Maps can overlap
other maps in each series; Map_series blocks those too. Condition series
intervals on fitted forecasts. None is independent confirmation.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import OUT, THEM, US, VALUE, build, dataset, first, intervals, logistic
from kyanitevalue16 import basis
from onyxvalue16 import arrays, episode
from scipy.special import expit


def paths(t, end, raw):
    log = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    lo, hi = np.searchsorted(log[:, 0], [t["r"], t["r"] + 1])
    rng = np.random.default_rng(16)
    seq = []
    ties = 0
    for n, (l, h) in enumerate(zip(lo, hi, strict=True)):
        branch = int(end[n])
        stamp = t["tick"][n] + t["age"] + 128
        row = log[l:h]
        row = row[row[:, 1] > stamp]
        if len(np.unique(row[:, 1])) < len(row):
            ties += 1
            row = row[np.lexsort((rng.random(len(row)), row[:, 1]))]
        for v in row[:, 3]:
            if US[branch] == 0 or THEM[branch] == 0:
                break
            rival = int(v // 5 != t["side"][n])
            seq.append((n, branch, 0, rival))
            branch -= 1 if rival else 6
        seq.append((n, branch, 1, 0))
    print("paths", t["age"], len(seq), ties, flush=True)
    return np.array(seq).T


def recurse(stop, settle, edge):
    table = settle.copy()
    for k in range(36):
        if US[k] > 0 and THEM[k] > 0:
            later = edge[:, :, k] * table[:, :, k - 1] + (1 - edge[:, :, k]) * table[:, :, k - 6]
            table[:, :, k] = stop[:, :, k] * settle[:, :, k] + (1 - stop[:, :, k]) * later
    return table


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
    direct = logistic(np.c_[lhs, q], y[tr])
    only = expit((rhs @ direct[:-3])[:, None] + direct[-3:] * now[te, None])
    scores = {"class": mean(price), "direct": (full.sum(2) * only).sum(1)}
    # Index training paths strictly inside the outer training block.
    ids, branch, last, next_enemy = seq[:, tr[seq[0]]]
    local = np.cumsum(tr)[ids] - 1
    assert np.array_equal(np.flatnonzero(tr)[local], ids)
    live = (US[branch] > 0) & (THEM[branch] > 0)
    # Distinguish a close fight, uneven numbers and tiny rosters.
    card = np.c_[VALUE, US + THEM, (US == THEM), np.abs(US - THEM), np.minimum(US, THEM) <= 2].astype("f")
    core = [0, 1, 2, 8, 10, 12, 13, 21, 22, 23]

    def solve(left, right, static=False):
        scale = now[ids] if static else size[branch]
        # Keep a minimum buy coefficient for terminal rosters.
        mult = now[te, None, None] if static else np.maximum(size, 2)[None, None, :]
        design = np.c_[left[local], buy[ids] * np.maximum(scale[:, None], 2), card[branch]]

        def fit(mask, target):
            w = logistic(design[mask], target[mask].astype("f"))
            n = len(w) - card.shape[1]
            return expit((right @ w[: n - 3])[:, None, None] + w[None, n - 3 : n, None] * mult + card @ w[n:])

        return fit(live, last), fit(last > 0, y[ids]), fit(last == 0, next_enemy)

    parts = solve(lhs, rhs)
    stopping, settle, edge = parts
    roll = recurse(*parts)
    scores["roll"] = mean(roll)
    scores["half"] = 0.5 * (scores["class"] + scores["roll"])
    scores["fair"] = mean(recurse(stopping, settle, edge * 0 + 0.5))
    scores["race"] = mean(recurse(stopping * 0, settle, edge))
    scores["static"] = mean(recurse(*solve(lhs, rhs, True)))
    scores["core_class"] = mean(conversion(lhs[:, core], rhs[:, core]))
    scores["core_roll"] = mean(recurse(*solve(lhs[:, core], rhs[:, core])))
    scores["core_half"] = 0.5 * (scores["core_roll"] + scores["core_class"])
    scores["equal_path"] = mean(np.where(US == THEM, 0.5 * (price + roll), price))
    scores["edge_path"] = mean(np.where(US != THEM, 0.5 * (price + roll), price))
    scores["core_mix"] = 0.5 * (scores["class"] + scores["core_roll"])
    for k, cols in [
        ("core_history", core + list(range(27, 35))),
        ("core_site", core + list(range(lhs.shape[1] - 5, lhs.shape[1]))),
    ]:
        scores[k] = mean(conversion(lhs[:, cols], rhs[:, cols]))
    return scores


def score(age, s, t, scope, idx, bank, rows):
    table = t["frame"].iloc[idx].reset_index(drop=True)
    y = t["win"][idx].astype(float)
    w = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(t["r"][idx], return_inverse=True, return_counts=True)
        w = 1 / n[inv]
    w = w / w.sum()
    pairs = [("class", "half"), ("class", "roll")]
    if scope in ("all", "first", "new", "fresh_round", "equal", "thin"):
        pairs.extend(
            [
                ("class", "core_class"),
                ("class", "core_mix"),
                ("class", "core_half"),
                ("class", "equal_path"),
                ("class", "edge_path"),
            ]
        )
    if scope == "all":
        pairs.extend(
            [
                ("direct", "half"),
                ("core_class", "core_roll"),
                ("core_class", "core_half"),
                ("core_roll", "roll"),
                ("static", "roll"),
                ("fair", "roll"),
                ("race", "roll"),
                ("core_class", "core_site"),
                ("core_class", "core_history"),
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
            for scope, ix in masks.items():
                if s == "strict" or scope in ("all", "first", "fresh_round", "thin"):
                    score(age, s, t, scope, ix, output, rows)
    pd.DataFrame(rows).to_csv(OUT / "peridotvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
