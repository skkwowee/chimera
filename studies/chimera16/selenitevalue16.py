"""Selenite. Does pricing the projected roster itself matter?

Primary strict impact friendly win Brier compares Quartz Mix Pool_gate
to Pool_current, plus a contrast with Peridot Core_mix. Keep the same
hypothetical purchase and two-second casualty forecast, the same Core
path covariates and the same half weight for Class. At the other half,
apply the recursive head if both teams have at least three survivors,
the pooled price otherwise. Current gates on the present roster,
projected gates on each possible count. Flat uses the same probability
of choosing the recursive head as projected, but gives it to every
scenario, testing the alignment of price with roster. Inverse swaps
the regimes. Added after inspecting Flat, Frequency replaces the forecast
mixing weight with the mean projected eligibility outcome in training
for the same current ordered roster. It has no personal or temporal input
in its gate. Gate rows score the projected event itself (both sides
still have at least three after two seconds). Constant uses half of each head. Recursive uses Peridot's
stop, conditional settlement and next casualty direction. Pool fits
the final side outcome on every training path state after two seconds
using the same regressors.

Secondary. Boundary recursively prices each generated state until the
first thin roster, then settles at Pool instead of recursing to a zero
roster. First estimates Pool on the first state only. Stage distinguishes
the two-second state from subsequent path states with a binary intercept,
margin, and side interaction. Test at the first state. Linked lets
team mean health, armor and equipment shrink in influence in proportion
to the square root of smaller projected team size divided by current
smaller size. The factor is zero for a wipe. Reverse applies the
opposite resource adjustment with otherwise identical information.
The linked variants retrain all path components under that restriction,
holding Class and the distribution over buys and losses fixed.

Only training paths and outcomes enter estimates. Held inputs are
public history, friendly telemetry, estimates of shared anonymous cues
and hypothetical purchases and losses. Death times, count at two
seconds and realized buy are never required at prediction. Estimates
of sight and hearing are proxies. The path process holds the observed
clock and other inputs fixed, randomizes order within tied deaths as
in Peridot and does not represent all postplant terminal mechanisms.
See Onyx for landmark eligibility and splits. First is per side-round.
Fresh_round excludes any round entering the +32 set for retrospective
scoring only. Maps can overlap series, Map_series excludes them. The
three landmarks overlap and refits reuse the same development examples.
Series intervals condition on predictions without correcting for reuse
or exploratory selection. Positive gain favors the model.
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

    def mix(value):
        return 0.5 * (scores["class"] + mean(value))

    left = lhs[:, core]
    right = rhs[:, core]
    minimum = np.minimum(US, THEM)
    thick = minimum >= 3
    scale = np.maximum(size, 2)
    allrows = np.ones_like(live)

    def heads(sign):
        learn = left[local].copy()
        learn[:, -3:] *= (1 + sign * (size[branch] / now[ids] - 1))[:, None]
        design = np.c_[learn, buy[ids] * scale[branch, None], card[branch]]

        def fit(mask, target, stage=False):
            matrix = design
            extras = 0
            if stage:
                matrix = np.c_[
                    matrix, start[:, None] * np.c_[np.ones(len(ids)), US[branch] - THEM[branch], learn[:, 3]]
                ]
                extras = 3
            w = logistic(matrix[mask], target[mask].astype("f"))
            n = left.shape[1]
            base = (right @ w[:n])[:, None]
            if sign:
                base = base + sign * (size / now[te, None] - 1) * (right[:, -3:] @ w[n - 3 : n])[:, None]
            if extras:
                base = base + w[-3] + (US - THEM) * w[-2] + right[:, 3, None] * w[-1]
            return expit(base[:, None, :] + w[None, n : n + 3, None] * scale + card @ w[n + 3 : n + 3 + card.shape[1]])

        stop = fit(live, last)
        settle = fit(last > 0, y[ids])
        edge = fit(last == 0, next_enemy)
        pooled = fit(allrows, y[ids])
        roll = recurse(stop, settle, edge)
        if not sign:
            scores["core_mix"] = mix(roll)
            scores["pool_mix"] = mix(pooled)
            scores["pool_current"] = np.where(thick[initial[te]], scores["core_mix"], scores["pool_mix"])
            weight = mean(thick)
            scores["flat"] = weight * scores["core_mix"] + (1 - weight) * scores["pool_mix"]
            np.testing.assert_array_equal(initial[tr], initial[tr].astype(int))
            cnt = np.bincount(initial[tr].astype(int), minlength=36)
            hits = np.bincount(initial[tr].astype(int), thick[count], minlength=36)
            freq = np.divide(hits, cnt, out=thick.astype(float), where=cnt > 0)[initial[te]]
            scores["frequency"] = freq * scores["core_mix"] + (1 - freq) * scores["pool_mix"]
            scores["gate_rate"] = freq
            scores["gate_projection"] = weight
            scores["constant"] = (scores["core_mix"] + scores["pool_mix"]) * 0.5
            scores["inverse"] = mix(np.where(thick, pooled, roll))
            scores["first_gate"] = mix(np.where(thick, roll, fit(start, y[ids])))
            scores["stage_gate"] = mix(np.where(thick, roll, fit(allrows, y[ids], True)))
            # An absorbing exit from the recursion as soon as either
            # side reaches two, even from a thick two-second roster.
            scores["boundary"] = mix(recurse(np.where(thick, stop, 1.0), np.where(thick, settle, pooled), edge))
        if sign == 1:
            scores["linked_pool"] = mix(pooled)
            scores["linked_core"] = mix(roll)
        return mix(np.where(thick, roll, pooled))

    scores["pool_gate"] = heads(0)
    scores["linked"] = heads(1)
    scores["reverse"] = heads(-1)
    return scores


def score(age, s, t, scope, idx, bank, rows):
    table = t["frame"].iloc[idx].reset_index(drop=True)
    y = t["win"][idx].astype(float)
    w = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(t["r"][idx], return_inverse=True, return_counts=True)
        w = 1 / n[inv]
    w = w / w.sum()

    pairs = [
        ("core_mix", "pool_gate"),
        ("pool_current", "pool_gate"),
        ("flat", "pool_gate"),
        ("frequency", "pool_gate"),
        ("frequency", "flat"),
        ("pool_gate", "linked"),
    ]
    if scope == "all" or (s == "strict" and scope in ("first", "thin")):
        pairs.extend([(a, "pool_gate") for a in ("class", "pool_mix", "inverse", "constant")])
        pairs.extend([("pool_gate", a) for a in ("boundary", "first_gate", "stage_gate")])
        pairs.extend([("reverse", "linked"), ("pool_mix", "linked_pool"), ("core_mix", "linked_core")])
    if scope == "all" or (s == "strict" and scope == "three"):
        pairs.append(("gate_rate", "gate_projection"))
    losses = {}
    for key, q in bank.items():
        p = q[idx]
        target = t["gate"][idx] if key.startswith("gate_") else y
        b = (p - target) ** 2
        log = -np.log(np.where(target, p, 1 - p).clip(1e-8))
        ece = abs(np.bincount(np.minimum(9, (10 * p).astype(int)), w * (target - p))).sum()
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
                rate=w @ (t["gate"][idx] if b.startswith("gate_") else y),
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
        masks["three"] = idx[np.minimum(n, m) == 3]
        t["gate"] = np.minimum(US[z[-2]], THEM[z[-2]]) >= 3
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
            losses = {
                k: round(float(np.mean((v - z[-1]) ** 2)), 8) for k, v in output.items() if not k.startswith("gate_")
            }
            print(age, s, losses, flush=True)
            if s == "strict":
                assert abs(losses["class"] - {0: 0.16558770, 16: 0.16312957, 32: 0.16570694}[age]) < 1e-6
                assert abs(losses["core_mix"] - {0: 0.16475621, 16: 0.16261416, 32: 0.16476869}[age]) < 1e-6
                assert abs(losses["pool_gate"] - {0: 0.16457943, 16: 0.1623414, 32: 0.16434480}[age]) < 1e-6
            for scope, ix in masks.items():
                if (s == "strict" and scope not in ("new", "solo", "ahead", "equal", "behind")) or scope == "all":
                    score(age, s, t, scope, ix, output, rows)
    pd.DataFrame(rows).to_csv(OUT / "selenitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
