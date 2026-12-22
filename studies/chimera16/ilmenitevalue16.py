"""Ilmenite. Joint two-second survivor counts on Garnet +16 clocks.

Primary on strict development: Full versus Hematite Ratio, friendly win
Brier. Keep the same Beyond estimate and nested three-series-group
calibration. Integrate the log survivor ratio over a full 6x6 table
rather than assigning one or zero losses outside the principal pair.
Account for coexisting and multiple losses outside the original pair
while preserving the estimated sign of their net change. No actual
attacker, enemy attributes, realized branches or deaths are needed
at inference. Friendly telemetry and public inputs as in Garnet.

Within each of Beyond's 18 branches per buy tier, predict a further
loss beyond the minimum required by that branch. Fit on feasible
branches with observed training labels. A zero sign can hide any
equal number of losses. For the other signs allow multiple losses on
the losing side alone or extra losses on both sides. For the rare
tails distribute the extra mass by observed training frequency for
that sign with an exchangeable small pseudocount and restrict to
available players. Do not exclude simultaneous deaths or early
round ends. The table forecasts both remaining counts, including
deaths by any cause. The outside-loss episode and multiple-loss
diagnostics concern only players beyond the original shooter and
victim. The counts score is summed multiclass Brier.

Pool uses an empirical expansion frequency for each sign, restricted
by living players. Balance_only expands only zero signs. More_only
expands only nonzero signs. Flat uses current numbers in calibration.
Conversion fits a fresh conditional win price using the 36 possible
remaining counts with shared roster slopes. Integrate at test for both
coarse and expanded distributions. Correct this forecast by nested
logit calibration. Combine learns how to mix the new conversion with
Full. Damped is a fixed half correction, matching Hematite Damp.
Direct uses same raw evidence for win. Clip log scores at 1e-9,
particularly relevant to the original structural zeros. The forecast
is for remaining numbers, not the exact casualty identities.

Exploratory controls after the primary. Sequence directly estimates
the joint distribution through continuation odds for successive
friendly losses, then opposing losses given the friendly count. Fit
on actual reached stages but enumerate hypothetical counts at test.
Use the same input variables, inferred purchases and conversion law
as Full. Independent multiplies the Sequence conditional count
marginals within buy tier. No_link similarly factors Full. This
preserves marginal information on each team's losses. Wrong and
Earlier perturb only the expansion hazard with reassigned helper
telemetry or injury-time activity while holding the same forecast of
the underlying pair and sign. Evaluate controls on outer folds.
Matrix adds a separate ridge intercept per joint survivor count
to Conversion. Compare this flexibility using the original table
and then the product of the two marginals for the same buy tier.
Monitor binary Brier and calibration of equal positive losses,
both teams suffering at least one death, and at least two losses
to either side. These include the principal pair. First means the
first eligible injury per side per round.
 All folds use only training
data, including every transform and every inner prediction. As in
Hematite, Maps allows other demos of the same series across maps.
Map_series removes those too. Strict excludes both clubs, event and
map. Series intervals condition on forecasts and do not account for
prior experimentation on development. Horizons and refits overlap.
"""

import numpy as np
import pandas as pd
from hematitevalue16 import (
    OUT,
    build,
    calibrate,
    dataset,
    events,
    features,
    first,
    intervals,
    logistic,
    mixprob,
    price,
    rest,
    scale,
    update,
)
from scipy.special import expit, logit

US, THEM = np.indices((6, 6)).reshape(2, 36)
RATIO = np.log((US + 0.4) / (THEM + 0.4))
VALUE = np.c_[RATIO * 3, US - THEM, (US == 0) * 4, (THEM == 0) * 4, (US == 1) * 2, (THEM == 1) * 2].astype("f")
SIGN = np.tile(np.arange(3), 6)
BRANCH = np.repeat(np.arange(6), 3)
LEFT = US[:, None] - (BRANCH >= 3)
RIGHT = THEM[:, None] - (BRANCH % 3 != 0)
A0 = (SIGN == 0).astype(int)
B0 = (SIGN == 2).astype(int)
BASE = 6 * (LEFT - A0) + RIGHT - B0
SHORT = np.eye(36)[BASE.clip(0, 35)]
A, B = np.indices((5, 5)).reshape(2, 25)
NET = np.sign(B - A) + 1


def survivors(t, raw, fate):
    r = t["r"]
    death = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    lo, hi = np.searchsorted(death[:, 0], [r, r + 1])
    counts = np.zeros((len(r), 2), int)
    for h, (l, u) in enumerate(zip(lo, hi, strict=True)):
        stamp, who = death[l:u, 1], death[l:u, 3]
        dt = stamp - t["tick"][h] - t["age"]
        down = who[(dt > 0) & (dt <= 128)]
        assert len(np.unique(down)) == len(down)
        enemy = down // 5 != t["side"][h]
        counts[h] = [(~enemy).sum(), enemy.sum()]
    others = counts - fate[:, :2].astype(int)
    assert np.all((others >= 0) & (others <= 4))
    code = 5 * others[:, 0] + others[:, 1]
    np.testing.assert_array_equal(NET[code], fate[:, 4])
    remain = np.c_[t["size"] + 1, t["other"]] - counts
    assert np.all(remain >= 0)
    return code, 6 * remain[:, 0] + remain[:, 1]


def candidates():
    # Availability only, no estimate of the held side's actual deaths.
    return (SIGN[:, None] == NET) & ((A + B) > 1) & (US[:, None, None] > A) & (THEM[:, None, None] > B)


MASK = candidates()
POSSIBLE = MASK.any(2)
LOC = (6 * (LEFT[:, :, None] - A) + RIGHT[:, :, None] - B).clip(0, 35)


def expand(code):
    # Smooth each rare tail then renormalize separately at every roster.
    prior = np.bincount(code, minlength=25) + 0.5 ** (A + B)
    weights = MASK * prior
    weights /= weights.sum(2, keepdims=True).clip(1e-12)
    table = np.zeros_like(SHORT)
    np.add.at(table, (np.arange(36)[:, None, None], np.arange(18)[None, :, None], LOC), weights)
    return table


def hazard(x, v, buy, branch, initial, code):
    large = (A[code] + B[code]) > 1
    keep = POSSIBLE[initial, branch]
    assert np.all(keep | ~large)
    sign = SIGN[branch]
    mean = (np.bincount(sign[keep & large], minlength=3) + 1) / (np.bincount(sign[keep], minlength=3) + 2)
    design = np.c_[x, buy * 4, 3 * np.eye(6, dtype="f")[BRANCH[branch]], 5 * np.eye(3, dtype="f")[sign]]
    w = logistic(design[keep], large[keep].astype("f"))
    offset = (v @ w[:-12])[:, None] + 4 * w[-12:-9]
    score = expit(offset[:, :, None] + 3 * w[-9:-3][BRANCH] + 5 * w[-3:][SIGN])
    return score, mean[SIGN]


def sequence(x, v, q, initial, end):
    # Two linked continuation-ratio distributions. At prediction the
    # opposing law is computed under every possible friendly loss count.
    n = len(v)
    friend = US[initial[0]] - US[end]
    foe = THEM[initial[0]] - THEM[end]
    stage = np.arange(5)

    def part(lost, roster, link):
        row, level = np.where((stage < roster[:, None]) & (stage <= lost[:, None]))
        reached = lost[row] > level
        mat = np.c_[x[row], 4 * q[row], 5 * np.eye(5, dtype="f")[level]]
        if link:
            mat = np.c_[mat, 3 * np.eye(6, dtype="f")[friend[row]], friend[row] * 2].astype("f")
        w = logistic(mat, reached.astype("f"))
        p = x.shape[1]
        base = (v @ w[:p])[:, None] + 4 * w[None, p : p + 3]
        eta = base[:, :, None] + 5 * w[None, None, p + 3 : p + 8]
        count = (THEM if link else US)[initial[1]]
        if link:
            shift = 3 * w[-7:-1] + 2 * w[-1] * np.arange(6)
            eta = eta[:, :, None] + shift[:, None]
        prob = expit(eta) * (stage < count.reshape((n,) + (1,) * (eta.ndim - 1)))
        tail = np.cumprod(prob, axis=-1)
        pmf = np.concatenate((1 - tail[..., :1], tail[..., :-1] - tail[..., 1:], tail[..., -1:]), axis=-1)
        return pmf

    a = part(friend, US[initial[0]], False)
    b = part(foe, THEM[initial[0]], True)
    joint = (a[:, :, :, None] * b).reshape(n, 3, 36)
    order = initial[1][:, None] - np.arange(36)
    valid = (US[initial[1], None] >= US) & (THEM[initial[1], None] >= THEM)
    result = np.take_along_axis(joint, order[:, None, :].clip(0), axis=2) * valid[:, None, :]
    np.testing.assert_allclose(result.sum(2), 1, atol=1e-5)
    return result


def unpair(table, tier):
    w = table.reshape(-1, 3, 6, 6)
    num = w.sum(3, keepdims=True) * w.sum(2, keepdims=True)
    return num.reshape(-1, 3, 36) / tier[:, :, None].clip(1e-12)


def project(z, tr, te, outer=False):
    x, public, moves, y, buy, fate, initial, code, end, old, wrong = z
    q = buy[tr]
    transform = scale(public, tr)
    xr = transform(public[tr])
    w = np.stack([logistic(xr, 1 - q[:, 0]), logistic(xr, q[:, 2])], 1)
    high, low = np.sort(expit(transform(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    mat = scale(x, tr)
    extra = scale(moves, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    a = np.c_[lhs, extra(moves[tr])[:, 1:]]
    v = np.c_[rhs, extra(moves[te])[:, 1:]]
    y0 = y[tr]
    states = (fate[tr, 0] * 3 + fate[tr, 1] + fate[tr, 2]).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, q, fate[tr], states, x[te, 1])
    mass, _ = mixprob(a, v, q, b, fate[tr])
    prob = (mass[:, :, :, None] * net).reshape(len(v), 3, 18)
    table = price(lhs, rhs, q, y0, branch, 18)
    beyond = (prob * table).sum((1, 2))
    wd = logistic(np.c_[a, q * 4], y0)
    direct = (b * expit((v @ wd[:-3])[:, None] + 4 * wd[-3:])).sum(1)

    law = expand(code[tr])
    vtest = v
    if outer:
        vtest = np.concatenate([v, np.c_[rhs, extra(old[te])[:, 1:]], np.c_[rhs, extra(wrong[te])[:, 1:]]])
    score, mean = hazard(a, vtest, q, branch, initial[tr], code[tr])
    if outer:
        score, prior_score, wrong_score = np.split(score, 3)
        tests = {"earlier": prior_score, "wrong": wrong_score}
        changes = {k: np.zeros((len(v), 3, 36)) for k in tests}
    score *= POSSIBLE[initial[te], None, :]
    pooled = POSSIBLE[initial[te], None, :] * mean
    counts = np.zeros((len(v), 3, 36))
    added = np.zeros_like(counts)
    prior = np.zeros_like(counts)
    balanced = np.zeros_like(counts)
    for k in np.unique(initial[te]):
        ids = initial[te] == k
        counts[ids] = prob[ids] @ SHORT[k]
        diff = law[k] - SHORT[k]
        if outer:
            for key, val in tests.items():
                changes[key][ids] = (prob[ids] * val[ids] * POSSIBLE[k]) @ diff
        added[ids] = (prob[ids] * score[ids]) @ diff
        prior[ids] = (prob[ids] * pooled[ids]) @ diff
        balanced[ids] = (prob[ids] * score[ids] * (SIGN == 1)) @ diff
    full = counts + added
    wc = logistic(np.c_[lhs, 4 * q, VALUE[end[tr]]], y0)
    cf = expit((rhs @ wc[:-9])[:, None, None] + 4 * wc[None, -9:-6, None] + (VALUE @ wc[-6:]))
    ratios = {}
    projections = {}
    for name, p in dict(
        ratio=counts, full=full, pool=counts + prior, balance_only=counts + balanced, more_only=full - balanced
    ).items():
        qhat = p.sum(1)
        assert np.min(qhat) > -1e-7
        np.testing.assert_allclose(qhat.sum(1), 1, atol=1e-5)
        ratios[name] = qhat @ RATIO
        if outer:
            projections[name] = qhat
    if outer:
        seq = sequence(a, v, q, (initial[tr], initial[te]), end[tr]) * b[:, :, None]
        laws = dict(
            sequence=seq,
            independent=unpair(seq, b),
            no_link=unpair(full, b),
            earlier=counts + changes["earlier"],
            wrong=counts + changes["wrong"],
        )
        basis = np.c_[VALUE, 4 * np.eye(36, dtype="f")]
        wm = logistic(np.c_[lhs, q * 4, basis[end[tr]]], y0)
        n = lhs.shape[1]
        cm = expit((rhs @ wm[:n])[:, None, None] + 4 * wm[None, n : n + 3, None] + (basis @ wm[n + 3 :]))
        for key, law1 in [("matrix", full), ("matrix_independent", laws["no_link"])]:
            projections["price_" + key] = (law1 * cm).sum((1, 2))
        for name, value in laws.items():
            projections[name] = value.sum(1)
            projections["price_" + name] = (value * cf).sum((1, 2))
        projections["dynamic"] = (prob * score).sum((1, 2))
        projections["fixed"] = (prob * pooled).sum((1, 2))
    return np.c_[
        beyond, direct, *ratios.values(), RATIO[initial[te]], (full * cf).sum((1, 2)), (counts * cf).sum((1, 2))
    ], projections


def design(p):
    b = logit(p[:, 0].clip(1e-6, 1 - 1e-6))
    slope = np.c_[np.full(len(b), 0.12), b * 0.12]
    v = {
        k: (b, np.c_[slope, 0.25 * p[:, col]])
        for col, k in enumerate(("ratio", "full", "pool", "balance_only", "more_only", "flat"), 2)
    }
    alt = logit(p[:, 8].clip(1e-6, 1 - 1e-6))
    v["combine"] = (b, np.c_[v["full"][1], 0.5 * (alt - b)])
    v["converted"] = (alt, np.c_[np.full(len(b), 0.12), alt * 0.12])
    return v


def fit(t, z, s):
    y = t["win"].astype(float)
    series = t["frame"].series.to_numpy()
    win = {}
    projection = {}
    for a, b in t["folds"][s]:
        tr = a[t["group"]]
        te = b[t["group"]]
        assert not np.intersect1d(t["group"][tr], t["group"][te]).size
        if s != "maps":
            assert not np.intersect1d(series[tr], series[te]).size
        p, f = project(z, tr, te, True)
        for k, v in f.items():
            projection.setdefault(k, np.zeros((len(y), *v.shape[1:])))[te] = v
        inner = np.full((len(y), p.shape[1]), np.nan)
        groups = np.random.default_rng(16).permutation(np.unique(series[tr]))
        for part in np.array_split(groups, 3):
            check = tr & np.isin(series, part)
            train = tr & ~check
            assert not np.intersect1d(series[train], series[check]).size
            inner[check] = project(z, train, check)[0]
        assert np.isfinite(inner[tr]).all() and np.isnan(inner[~tr]).all()
        train = design(inner[tr])
        bank = dict(beyond=p[:, 0], direct=p[:, 1], conversion=p[:, 8], coarse=p[:, 9])
        for k, (base, x) in design(p).items():
            offset, inputs = train[k]
            bank[k] = expit(base + x @ update(inputs, y[tr], offset))
        for name in ("ratio", "full"):
            bank["damp" if name == "ratio" else "damped"] = expit(0.5 * (logit(bank["beyond"]) + logit(bank[name])))
        for k, v in bank.items():
            win.setdefault(k, np.zeros(len(y)))[te] = v
    for k in list(projection):
        if k.startswith("price_"):
            win[k[6:]] = projection.pop(k)
    return win, projection


def report(rows, split, task, scope, frame, y, bank, pairs):
    n = len(frame)
    w = np.ones(n) / n
    values = {k: (p - y) ** 2 if y.ndim == 1 else ((p - y) ** 2).sum(1) for k, p in bank.items()}
    log = {
        k: -np.log(np.where(y > 0, p, 1 - p).clip(1e-9)) if y.ndim == 1 else -np.log((y * p).sum(1).clip(1e-9))
        for k, p in bank.items()
    }

    def bounds(cost):
        return intervals(frame, w, np.column_stack([cost[a] - cost[b] for a, b in pairs]))

    ci = bounds(values)
    ll = bounds(log)
    for i, (a, b) in enumerate(pairs):
        more = {}
        if y.ndim == 1:
            more = dict(
                rate=y.mean(),
                mean=bank[b].mean(),
                ref_mean=bank[a].mean(),
                ece=calibrate(y, bank[b], w)["ece10"],
                ref_ece=calibrate(y, bank[a], w)["ece10"],
            )
        else:
            more = dict(
                correct=(bank[b].argmax(1) == y.argmax(1)).sum(), ref_correct=(bank[a].argmax(1) == y.argmax(1)).sum()
            )
        rows.append(
            dict(
                split=split,
                task=task,
                scope=scope,
                ref=a,
                model=b,
                n=n,
                series=frame.series.nunique(),
                base=values[a].mean(),
                brier=values[b].mean(),
                gain=(values[a] - values[b]).mean(),
                low=ci["series_low"][i],
                high=ci["series_high"][i],
                up=ci["series_up"][i],
                omit=ci["series_omit_min"][i],
                logloss=log[b].mean(),
                ref_log=log[a].mean(),
                log_gain=(log[a] - log[b]).mean(),
                log_low=ll["series_low"][i],
                log_high=ll["series_high"][i],
                **more,
            )
        )


def main():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 16)
    stock, public, moves, buy = features(t, d)
    fate, _ = events(t, raw)
    code, end = survivors(t, raw, fate)
    y = t["win"].astype("f")
    initial = ((t["size"] + 1) * 6 + t["other"]).astype(int)
    z = stock, np.c_[stock, public], moves[0], y, buy, fate, initial, code, end, moves[1], moves[2]
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    masks = dict(all=np.arange(len(y)), first=init, later=np.setdiff1d(np.arange(len(y)), init))
    series = t["frame"].series.to_numpy()[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(series, series[b]), b) for a, b in t["folds"]["maps"]]
    rows = []
    print(
        "extra two+, equal losses", ((A + B)[code] > 1).sum(), ((A[code] == B[code]) & (A[code] > 0)).sum(), flush=True
    )
    for split in t["folds"]:
        win, p = fit(t, z, split)
        scores = {k: round(float(((v - y) ** 2).mean()), 8) for k, v in win.items()}
        print(
            split, {k: scores[k] for k in ("ratio", "full", "conversion", "matrix", "direct", "sequence")}, flush=True
        )
        ref = dict(strict=0.1641108647, teams=0.1623422153, maps=0.1642553578, map_series=0.1650519832)
        assert abs(scores["ratio"] - ref[split]) < 1e-6
        for key, ix in masks.items():
            frame = t["frame"].iloc[ix].reset_index(drop=True)
            pairs = [
                (k, "full") for k in ("ratio", "damp", "direct", "pool", "flat", "beyond", "balance_only", "more_only")
            ] + [
                ("damp", "damped"),
                ("ratio", "combine"),
                ("ratio", "conversion"),
                ("ratio", "converted"),
                ("coarse", "conversion"),
            ]
            pairs.extend(
                [(k, "conversion") for k in ("direct", "damp", "sequence", "no_link", "earlier", "wrong")]
                + [("independent", "sequence"), ("conversion", "matrix"), ("matrix_independent", "matrix")]
            )
            report(rows, split, "win", key, frame, y[ix].astype(float), {k: v[ix] for k, v in win.items()}, pairs)
            count = {k: v[ix] for k, v in p.items() if v.ndim == 2}
            report(
                rows,
                split,
                "counts",
                key,
                frame,
                np.eye(36)[end[ix]],
                count,
                [
                    (k, "full")
                    for k in ("ratio", "pool", "balance_only", "more_only", "sequence", "no_link", "earlier", "wrong")
                ]
                + [("independent", "sequence")],
            )
            if key == "all":
                f = US[initial[ix], None] - US
                e = THEM[initial[ix], None] - THEM
                for task, select in dict(
                    both=(f > 0) & (e > 0), even=(f > 0) & (f == e), multiple=(f >= 2) | (e >= 2)
                ).items():
                    truth = select[np.arange(len(ix)), end[ix]].astype(float)
                    forecasts = {k: (v * select).sum(1) for k, v in count.items()}
                    report(
                        rows,
                        split,
                        task,
                        key,
                        frame,
                        truth,
                        forecasts,
                        [(k, "full") for k in ("ratio", "no_link", "sequence", "pool")],
                    )
            report(
                rows,
                split,
                "extra",
                key,
                frame,
                ((A + B)[code[ix]] > 1).astype(float),
                {k: p[k][ix] for k in ("fixed", "dynamic")},
                [("fixed", "dynamic")],
            )
    pd.DataFrame(rows).to_csv(OUT / "ilmenitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
