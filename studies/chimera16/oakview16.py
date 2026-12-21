"""Prospective personal firearm warning calibration. Development only.

Uses Northview's eligible quiet player-clocks, anonymous cue proxies, Mix
features and outcome definitions. No opposing identity, unseen enemy position,
private damage dealt, cue-source labels or future survival filter. The input
risk set has no estimated screen contact at three samples, personal gunfire
or HP decline during the last second. Cues do not establish hearing or intent.

Soon means firing a gun or opposing gun HP damage either way by five seconds.
Risk requires Soon and no own shot, opposing HP exchange, opposing kill or
death before one second. Harm also requires gun HP damage by five seconds.
Earlier action or round end without success counts against the alert.

Outer fits exclude event, map and both teams. Each outer calibration uses
four inner event groups within those training demos only. Teams and maps may
recur inside these inner folds. Assert raw scores reproduce North. Scalar
calibrates each raw score alone. Record uses only rising maxima across slots
in inner rounds, an alert-selection diagnostic. Risk and Harm multiply
calibrated activity, clean timing given activity and damage given clean timing.
Conditional logits use rounded training scores and smoothed offset priors.
Joint fits direct ridge residuals from all four raw scores, Stage adds clock and
nearest ally gap interactions, Pulse adds anonymous step-bin interactions.
Past adds the player's own earlier eligible scores only. Availability tests
only presence and age of a previous pause over Pulse. Combined adds both.
Only the conditional chain enforces coherent scores. All forecasts are applied
without knowing later contact or combat outcomes.

First takes earliest qualifying pause per round, highest probability then
lowest slot. This aggregates personal scores for offline replay review.
North_first and added_first fix North's first 0.40 calls. Initial requires
100 HP and no own gunfire since freeze. Strict_history additionally excludes
prior opposing damage or gunfire since freeze as a separate retrospective
check without requiring 100 HP. No_step means no unmatched bins in the last
second. Matched selects a cutoff using held score ranks for fixed volumes,
never outcomes. Even at equal volume different cutoffs may change timing.
Vs_raw and vs_risk compare damage ranking against North and Oak clean activity
respectively. Lift compares precision across selections. Same means same
pause and slot, earlier and later compare clocks in common rounds.

Gain is paired Brier improvement over ref at identical calls. Calibration is
observed minus predicted. Early is activity disqualified by timing. Lead is
median seconds to first personal gun activity among target successes. Pointwise
95% intervals resample series with scores and selections fixed. Exploratory,
no adjustment for multiple comparisons. Deck keys use North row order."""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development
from marshview16 import first
from northview16 import setup, targets
from scipy.special import expit, logit


def load():
    d, h = development()[:2]
    t, u, x, forms = setup(d, h)
    y = targets(u)
    keys = ["risk", "harm", "soon", "short"]
    with np.load(OUT / "northview-local.npz") as z:
        for key in ("r", "i", "j"):
            np.testing.assert_array_equal(z[key], t[key])
        ref = np.column_stack([z[key] for key in keys])
    return d, t, u, x[:, forms["mix"]] / 2, np.column_stack([y[key] for key in keys]).astype(float), ref


def binscore(score):
    return np.rint(score * 100).clip(0, 100).astype(int)


def shape(v):
    return np.c_[v, v**2, np.maximum(0, v - 0.1), np.maximum(0, v - 0.3), np.maximum(0, v - 0.5)]


def logistic(q, e, base, feat):
    weight = np.where(q > 0)[0]
    a = feat[weight]
    mass = q[weight]
    prior = logit(base.clip(0.002, 0.998))
    beta = np.zeros(a.shape[1])
    reg = np.eye(len(beta)) * 2
    reg[0, 0] = 0.25
    for _ in range(8):
        prob = expit(prior[weight] + a @ beta)
        gradient = a.T @ (e[weight] - mass * prob) - reg @ beta
        curvature = (a.T * (mass * prob * (1 - prob))) @ a + reg
        step = np.linalg.solve(curvature, gradient)
        beta += step
        if np.max(abs(step)) < 1e-7:
            break
    return expit(prior + feat @ beta)


def scalar(train, y, test, weights=None):
    grid = np.arange(101) / 100
    q = np.bincount(binscore(train), weights=weights, minlength=101)
    e = np.bincount(binscore(train), weights=y if weights is None else y * weights, minlength=101)
    feat = np.c_[np.ones(len(grid)), shape(grid), np.log(grid + 0.01)]
    smooth = logistic(q, e, grid, feat)
    return np.interp(test, grid, smooth)


def conditional(a, b, target, ta, tb, mean):
    # Model P(B|A) for nested events using the two ridge scores.
    def code(x, y):
        return binscore(x) * 101 + binscore(y)

    train = code(a, b)
    q = np.bincount(train, minlength=10201)
    e = np.bincount(train, weights=target, minlength=10201)
    cell = np.flatnonzero(q)
    relevant = np.union1d(cell, code(ta, tb))
    x, y = (relevant // 101) / 100, (relevant % 101) / 100
    prior = ((y + 0.1 * mean) / (x + 0.1)).clip(0.02, 0.98)
    feat = np.c_[np.ones(len(x)), shape(x), y, prior, logit(prior)]
    pred = logistic(q[relevant], e[relevant], prior, feat)
    return pred[np.searchsorted(relevant, code(ta, tb))]


def records(clock, group, score, player):
    # The highest score at a clock is eligible for a first crossing
    # only when it exceeds every earlier clock in the same round.
    order = np.lexsort((player, -score, clock, group))
    g = group[order]
    value = score[order] + g * 2.0
    prior = np.maximum.accumulate(value)
    take = np.r_[True, value[1:] > prior[:-1]]
    keep = np.zeros(len(score), bool)
    keep[order[take]] = True
    return keep


def calibrate(raw, truth, test, clock, group, player):
    risk, harm, soon, short = raw.T
    a, b, c, d = test.T
    contact = truth[:, 2] > 0
    clean = truth[:, 0] > 0
    hazard = scalar(soon, truth[:, 2], c)
    time = conditional(soon[contact], short[contact], 1 - truth[contact, 0], c, d, 0.2)
    severity = conditional(risk[clean], harm[clean], truth[clean, 1], a, b, 0.68)
    net = hazard * (1 - time)
    out = dict(
        risk=net,
        harm=net * severity,
        soon=hazard,
        earlier=hazard * time,
        given_harm=severity,
        raw=a,
        raw_harm=b,
        raw_soon=c,
        raw_short=d,
    )
    for name, j in [("clean", 0), ("damage", 1)]:
        v = raw[:, j]
        keep = records(clock, group, v, player)
        out["scalar_" + name] = scalar(v, truth[:, j], test[:, j])
        out["record_" + name] = scalar(v[keep], truth[keep, j], test[:, j])
    return out


def dynamics(score, t, ix, groups):
    # Past eligible pauses for this player only. Current team and enemy
    # scores are unavailable, even when the spectator selects a single call.
    unit = groups[ix] * 10 + t["j"][ix]
    order = np.lexsort((t["r"][ix], unit))
    idx = unit[order]
    previous = np.r_[False, idx[1:] == idx[:-1]]
    prior = np.zeros((len(ix), 3))
    prior[order[previous]] = score[order[:-1][previous[1:]], :3]
    maxpast = np.zeros(len(ix))
    value = score[order, 0] + 2.0 * idx
    maxpast[order[previous]] = (np.maximum.accumulate(value)[:-1] - 2.0 * idx[:-1])[previous[1:]]
    a, b, c, e = score.T
    x = t["bins"][ix] / 4
    z = t["old_bins"][ix] / 4
    time = t["seconds"][ix] / 90
    ally = t["gap"][ix].clip(0, 1200) / 1200
    exists = np.zeros(len(ix))
    exists[order] = previous
    gap = np.zeros(len(ix))
    gap[order[previous]] = np.diff(t["seconds"][ix][order])[previous[1:]] / 30
    history = np.c_[maxpast, prior, prior[:, 0] * a, prior[:, 1] * b, maxpast * c, (maxpast > a) * c]
    base = np.c_[
        np.ones(len(a)),
        a,
        b,
        c,
        e,
        c**2,
        b**2,
        c * e,
        a**2,
        e**2,
        np.maximum(0, b - 0.3),
        np.maximum(0, a - 0.4),
        np.maximum(0, c - 0.55),
    ]
    extra = np.c_[time, ally, c * time, c * ally, c**2 * time, x, z, x * z, c * x, c * z, c * x * z, history]
    return np.column_stack([base, extra, exists, exists * a, exists * c, gap, gap * a, gap * c])


def dynamic_fit(raw, truth, test, t, sub, ids, g):
    x = dynamics(raw, t, sub, g)
    w = dynamics(test, t, ids, g)
    y = truth[:, :2] - raw[:, :2]
    result = {}
    for name, cols in [
        ("joint", slice(13)),
        ("stage", slice(18)),
        ("pulse", slice(24)),
        ("past", slice(32)),
        ("availability", np.r_[0:24, 32:38]),
        ("combined", slice(38)),
    ]:
        a = x[:, cols]
        n = a.shape[1]
        beta = np.linalg.solve(a.T @ a + 5 * np.eye(n), a.T @ y)
        pred = (test[:, :2] + w[:, cols] @ beta).clip(0, 1)
        result[name + "_clean"] = pred[:, 0]
        result[name + "_damage"] = pred[:, 1]
    return result


def nested(d, t, x, y, ref):
    r = t["r"]
    g = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, slot = np.unique(demo, return_index=True, return_inverse=True)
    pieces = [np.flatnonzero(slot == j) for j in range(len(ix))]
    # Group inner predictions by tournament. All calibration rows are
    # members of this outer training set and their event is held out.
    event = d.event.to_numpy()[r[ix]]
    fold = pd.factorize(event)[0] % 4
    for ix_round in d.groupby(["series", "demo", "round"]).indices.values():
        assert np.all(np.diff(d.seconds.to_numpy()[ix_round]) >= 5)
    assert np.unique(r * 10 + t["j"]).size == len(r)
    gram = np.stack([x[b].T @ x[b] for b in pieces])
    rhs = np.stack([x[b].T @ y[b] for b in pieces])
    penalty = 20 * np.eye(x.shape[1])
    penalty[0, 0] = 0

    def predict(train, hold):
        assert train.any() and not np.any(train & hold)
        idx = np.concatenate([pieces[j] for j in np.flatnonzero(hold)])
        w = np.linalg.solve(gram[train].sum(0) + penalty, rhs[train].sum(0))
        return idx, (x[idx] @ w).clip(0, 1)

    filled = np.zeros(len(x), int)
    p = {}
    for train, test in partners(d, r[ix], 0, "both", True):
        ids, outer = predict(train, test)
        np.testing.assert_allclose(outer, ref[ids], atol=1e-7)
        parts = []
        raw = []
        for f in np.unique(fold[train]):
            hold = train & (fold == f)
            eligible = train & (fold != f)
            assert not np.isin(event[hold], event[eligible]).any()
            where, inner = predict(eligible, hold)
            parts.append(where)
            raw.append(inner)
        sub = np.concatenate(parts)
        assert np.all(train[slot[sub]]) and len(sub) == sum(len(pieces[j]) for j in np.flatnonzero(train))
        forecasts = calibrate(np.vstack(raw), y[sub], outer, r[sub], g[sub], t["j"][sub])
        forecasts.update(dynamic_fit(np.vstack(raw), y[sub], outer, t, sub, ids, g))
        for key, value in forecasts.items():
            p.setdefault(key, np.zeros(len(x)))[ids] = value
        filled[ids] += 1
    assert (filled == 1).all()
    assert np.all(p["harm"] <= p["risk"]) and np.all(p["risk"] <= p["soon"])
    return p


def evaluate(d, t, u, p):
    y = targets(u)
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = pd.factorize(d.series.to_numpy()[r])[0]
    n = series.max() + 1
    draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)
    rows = []
    assert (y["risk"] <= y["soon"]).all() and (y["harm"] <= y["risk"]).all()

    def band(k, v):
        count = np.bincount(series[k], minlength=n)
        sums = np.bincount(series[k], v, minlength=n)
        denom = draws @ count
        rat = (draws @ sums) / np.maximum(denom, 1)
        return np.where(denom > 0, rat, np.nan)

    def bounds(v):
        return np.nanquantile(v, [0.025, 0.975])

    def summarize(k, task, name, scope, setting, base, reference=None):
        if not len(k):
            return
        y0 = y[task][k]
        estimate = p[name][k]
        delta = (p[base][k] - y0) ** 2 - (estimate - y0) ** 2
        low, high = bounds(band(k, delta))
        gl, gh = bounds(band(k, y0 - estimate))
        lead = u["first"][k[y0]]
        a = dict(
            task=task,
            model=name,
            ref=base,
            scope=scope,
            setting=setting,
            n=len(k),
            series=len(np.unique(series[k])),
            rounds=len(np.unique(seq[k])),
            observed=y0.sum(),
            false=len(k) - y0.sum(),
            rate=y0.mean(),
            estimate=estimate.mean(),
            calibration=(y0 - estimate).mean(),
            cal_low=gl,
            cal_high=gh,
            brier=np.mean((estimate - y0) ** 2),
            gain=delta.mean(),
            low=low,
            high=high,
            activity=y["soon"][k].sum(),
            clean=y["risk"][k].sum(),
            harm=y["harm"][k].sum(),
            early=(y["soon"][k] & ~y["risk"][k]).sum(),
            none=(~y["soon"][k]).sum(),
            lead=np.median(lead) / 64 if len(lead) else np.nan,
        )
        if reference is not None:
            common, b, c = np.intersect1d(seq[k], seq[reference], return_indices=True)
            z = y[task][reference]
            lo, hi = bounds(band(k, y0) - band(reference, z))
            a.update(
                base_rate=z.mean(),
                lift=y0.mean() - z.mean(),
                lift_low=lo,
                lift_high=hi,
                common=len(common),
                same=(k[b] == reference[c]).sum(),
                earlier=(r[k[b]] < r[reference[c]]).sum(),
                later=(r[k[b]] > r[reference[c]]).sum(),
            )
        rows.append(a)

    for task, models in [
        (
            "risk",
            [
                "raw",
                "scalar_clean",
                "record_clean",
                "joint_clean",
                "stage_clean",
                "pulse_clean",
                "past_clean",
                "availability_clean",
                "combined_clean",
                "risk",
            ],
        ),
        (
            "harm",
            [
                "raw_harm",
                "scalar_damage",
                "record_damage",
                "joint_damage",
                "stage_damage",
                "pulse_damage",
                "past_damage",
                "availability_damage",
                "combined_damage",
                "harm",
            ],
        ),
        ("soon", ["raw_soon", "soon"]),
    ]:
        base = models[0]
        fixed = first(t, seq, p[base] >= 0.4, p[base])
        for name in models:
            score = p[name]
            summarize(np.arange(len(r)), task, name, "all", 0, base)
            summarize(fixed, task, name, "north_first", 0.4, base)
            if name.startswith(("stage_", "pulse_", "past_", "availability_", "combined_")):
                prior = {
                    "stage_": "joint_",
                    "pulse_": "stage_",
                    "past_": "pulse_",
                    "availability_": "pulse_",
                    "combined_": "availability_",
                }[name[: name.index("_") + 1]] + name.split("_")[1]
                summarize(np.arange(len(r)), task, name, "added", 0, prior)
                summarize(fixed, task, name, "added_first", 0.4, prior)
            if task == "soon" or name.startswith(("availability_", "combined_")):
                continue
            for cut in [0.25, 0.3, 0.35, 0.4, 0.45]:
                k = first(t, seq, score >= cut, score)
                summarize(k, task, name, "first", cut, base)
            if name in [task, "past_damage", "past_clean"]:
                for label, mask in [
                    ("initial", (t["hp"] == 100) & t["no_discharge"]),
                    ("strict_history", t["no_history"]),
                    ("no_step", t["bins"] + t["old_bins"] == 0),
                ]:
                    k = first(t, seq, mask & (score >= 0.4), score)
                    summarize(k, task, name, label, 0.4, base)
        # Retrospective budget matching by score only. Use the original
        # score as first tiebreak and clock and slot for otherwise exact ties.
        ranked = {}
        for name in models + ([] if task == "risk" else ["raw", "risk"]):
            if name.startswith(("availability_", "combined_")):
                continue
            score = p[name]
            order = np.lexsort((-t["j"], -r, p[base], score))
            rank = np.empty(len(r), int)
            rank[order] = np.arange(len(r))
            maxima = np.full(seq.max() + 1, -1)
            np.maximum.at(maxima, seq, rank)
            cutoffs = np.sort(maxima)
            for budget in [97, 231, 500, 692, 1000]:
                cut = cutoffs[-budget]
                k = first(t, seq, rank >= cut, score)
                assert len(k) == budget
                ranked[name, budget] = k
                if name in models:
                    summarize(k, task, name, "matched", budget, base, ranked[base, budget])
                if task == "harm" and name in ["risk", "raw"]:
                    # Contrast damage score against clean activity ranking.
                    summarize(ranked["harm", budget], task, "harm", "vs_" + name, budget, base, k)
    pd.DataFrame(rows).to_csv(OUT / "oakview.csv", index=False, float_format="%.9g")


def run():
    d, t, u, x, y, ref = load()
    p = nested(d, t, x, y, ref)
    np.savez_compressed(OUT / "oakview-local.npz", r=t["r"], j=t["j"], i=t["i"], **p)

    evaluate(d, t, u, p)


if __name__ == "__main__":
    run()
