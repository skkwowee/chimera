"""Hematite. Nested conversion at the +16 friendly injury clock.

Primary on strict development. Trust against Garnet Beyond, Brier
and log loss in nats. Refit Beyond, Rescue, Direct and Inferred on
the eligible outer training partition only. Within that partition
split series in three groups, refit each forecast and its preprocessing
on two groups and predict the third. Inner groups separate series,
not necessarily teams or maps. The outer exclusions apply to every
inner fit and every adjustment. Repeated games and clocks of one
series never straddle inner train and prediction. Prior public results
in the same demo are online inputs, never fitted on the held labels.

Trust fits a ridge logistic offset on these inner held forecasts.
Start from Beyond log odds. Permit temperature and bias adjustments
and shrinkage toward Direct and Rescue. Allow the weights to change
between first and subsequent eligible injuries to the side in the
round. Fixed scales describe coefficient prior standard deviations.
No static test calibration, held model selection or future event
conditioning. Temperature does not mix forecasts. Global drops the
timing interaction. Channel additionally decomposes the contribution
of updating each endpoint and responding teammates. Reserve a
fixed average of Direct and Beyond as a control. Oracle labels for
buy, endpoints and other casualties are training supervision only.
See garnetvalue16 for data construction and inherited limitations.

Exploratory after primary. Cliff addresses endings that need
different prices as teams get smaller. Approximate losses outside
the initial pair by the sign of their net difference, assigning
one death on the losing side if nonzero and none if tied. This
understates actual deaths. Pool over all 18 projected states.
Predict corrections from expected log survivor ratio, chance of
zero survivors on either side under this approximation, and
interaction of public deadline with the chance of either side
being depleted. The death horizon is two seconds and not a
terminal game prediction. Current substitutes no loss for every
branch. Contrast with direct and casualty timing corrections.
Further exploratory controls. Ratio uses only expected log numbers,
Finish only projected wipes and pressure. Force pushes projected
extinction toward a deterministic endpoint, discounting by the
learned training-fold correction. Exclude projected mutual wipes and
known postplants from that term. No exact terminal claim: there can
be a plant in the next two seconds, and net difference hides matching
deaths. Count fits an additional pair of conditional hazards for the
occurrence of any other death on each side within the same horizon.
Treat these two risks as independent given buy and pair outcome
and count one extra casualty when positive, including simultaneous
losses on both sides. This may also understate total deaths.
Flat removes all projected outcomes from this correction, retaining
only the current log roster ratio. Current, Flat and Ratio all keep
the same Beyond base forecast and intercept and slope corrections.

Ratio follow-up. Stale and Wrong change only the projected roster
correction, keeping Beyond fixed. Stale substitutes injury-time motion,
posture, firearm discharge and player state summaries. Wrong rotates
helper activity among live allies. Train the same calibration on each
control within the outer training partition. Dynamic learns separate
coefficients for current numbers and projected change, Pulse uses
projected change only alongside a bias and slope on Beyond. Damp is
an even log-odds blend of Beyond with Ratio as a shrinkage check.
Print the median strict fold coefficients as intercept, log-odds
slope and shift per unit projected log ratio.

Scope is per injury and side. First ties use original event order.
Calibration includes ECE in ten fixed bins, bias and a descriptive
reliability slope fit on the reported scores only, never fed back.
Intervals resample whole series conditional on the outer predictions.
Teams and maps are overlapping refits, not validation. The maps
refit mirrors Garnet's map exclusion alone, so other maps of a
held series can enter that refit's training set. No demo is shared.
Map_series also excludes all series represented on that map.
Strict and teams exclude test events and both clubs. Development
selection and parameter uncertainty are outside the intervals.
"""

import numpy as np
import pandas as pd
from garnetvalue16 import OUT, build, dataset, events, features, first, logistic, mixprob, price, rest, scale
from scipy.special import expit, logit
from tidetail16 import intervals
from zephyrflow16 import calibrate


def extra_deaths(t, raw):
    r = t["r"]
    death = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    lo, hi = np.searchsorted(death[:, 0], [r, r + 1])
    out = np.zeros((len(r), 2), "f")
    for h, (l, u) in enumerate(zip(lo, hi, strict=True)):
        stamp, who = death[l:u, 1], death[l:u, 3]
        dt = stamp - t["tick"][h] - t["age"]
        take = (dt > 0) & (dt <= 128) & (who != t["v"][h]) & (who != t["k"][h])
        enemy = who[take] // 5 != t["side"][h]
        out[h] = [np.any(~enemy), np.any(enemy)]
    return out


def project(z, tr, te):
    x, public, dynamic, buy, y, fate, m, other, older, wrong = z
    states = (fate[:, 0] * 3 + fate[:, 1] + fate[:, 2]).astype(int)
    full_state = 3 * states + fate[:, 4].astype(int)
    y0 = y[tr]
    q = buy[tr]
    p = scale(public, tr)
    train = p(public[tr])
    w = np.stack([logistic(train, 1 - q[:, 0]), logistic(train, q[:, 2])], 1)
    high, low = np.sort(expit(p(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    mat = scale(x, tr)
    extra = scale(dynamic, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    a = np.c_[lhs, extra(dynamic[tr])[:, 1:]]
    v = np.c_[rhs, extra(dynamic[te])[:, 1:]]

    def direct(a, v):
        w = logistic(np.c_[a, 4 * q], y0)
        return (b * expit((v @ w[:-3])[:, None] + 4 * w[-3:])).sum(1)

    table = price(lhs, rhs, q, y0, full_state[tr], 18).reshape(te.sum(), 3, 6, 3)
    local = price(lhs, rhs, q, y0, states[tr], 6)
    contrasts = np.concatenate([v, np.c_[rhs, extra(older[te])[:, 1:]], np.c_[rhs, extra(wrong[te])[:, 1:]]])
    net, prior, reverse = np.split(rest(a, contrasts, q, fate[tr], states[tr], np.tile(m[te], 3)), 3)
    masses, projections = mixprob(a, contrasts, q, np.tile(b, (3, 1)), fate[tr])
    mass, past, peer = np.split(masses, 3)
    proj = projections[: len(mass)]
    beyond = (mass[:, :, :, None] * table * net).sum((1, 2, 3))
    rescue = (mass * local).sum((1, 2))
    chance = (mass[:, :, :, None] * net).sum(1)
    n, k = x[te, 0, None, None], x[te, 1, None, None]
    friendly = n - (np.arange(6)[:, None] >= 3) - (np.arange(3) == 0)
    rival = k - (np.arange(6)[:, None] % 3 != 0) - (np.arange(3) == 2)

    def strength(n, k):
        ratio = np.log((n + 0.4) / (k.clip(0) + 0.4))
        signed = x[te, 12, None, None]
        return np.stack(
            [ratio, (n == 0) * 1.0, (k <= 0) * 1.0, signed / (n + 0.5), signed / (k.clip(0) + 0.5)], axis=-1
        )

    after = (chance[:, :, :, None] * strength(friendly, rival)).sum((1, 2))
    before = strength(n, k)[:, 0, 0]
    # Use loss labels only during training. Predict both additional risks
    # under all 18 hypotheses, enforce supporters available.
    xx = np.c_[a, q * 4, 3 * np.eye(6, dtype="f")[states[tr]]]
    coeff = np.stack([logistic(xx, col) for col in other[tr].T], 1)
    prob = expit((v @ coeff[:-9])[:, None, None] + 4 * coeff[None, -9:-6, None] + 3 * coeff[None, None, -6:])
    loss, kill = prob[:, :, :, 0], prob[:, :, :, 1] * (k > 1)
    pair = np.stack([(1 - loss) * (1 - kill), loss * (1 - kill), (1 - loss) * kill, loss * kill], 3)
    f = n - (np.arange(6)[:, None] >= 3) - np.array([0, 1, 0, 1])
    e = k - (np.arange(6)[:, None] % 3 != 0) - np.array([0, 0, 1, 1])
    summed = ((mass[:, :, :, None] * pair).sum(1)[:, :, :, None] * strength(f, e)).sum((1, 2))
    correction = (
        (mass[:, :, :, None] * net) * ((rival[:, None] == 0) & (friendly[:, None] > 0)) * (1 - table)
        - (mass[:, :, :, None] * net) * ((friendly[:, None] == 0) & (rival[:, None] > 0)) * table
    ).sum((1, 2, 3))
    bound = logit((beyond + correction).clip(0.001, 0.999)) - logit(beyond.clip(0.001, 0.999))
    bound *= 1 - x[te, 9]
    ratio = strength(friendly, rival)[:, :, :, 0]
    stale = ((past[:, :, :, None] * prior).sum(1) * ratio).sum((1, 2))
    shifted = ((peer[:, :, :, None] * reverse).sum(1) * ratio).sum((1, 2))
    return np.c_[
        beyond, rescue, direct(a, v), direct(lhs, rhs), proj[:, :3], before, after, summed, bound, stale, shifted
    ]


def update(x, target, base):
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = expit(base + x @ w)
        g = x.T @ (target - p) - w
        h = x.T @ (x * (p * (1 - p))[:, None]) + np.eye(x.shape[1])
        step = np.linalg.solve(h, g)
        w += step
        if abs(step).max() < 1e-7:
            break
    assert abs(step).max() < 1e-5
    return w


def adjust(p, timing, center):
    b, r, d, inferred = logit(p[:, :4].clip(1e-6, 1 - 1e-6)).T
    victim, enemy, helper = (p[:, 4:7] - center).T
    temperature = np.c_[np.full(len(b), 0.12), 0.12 * b]
    mix = np.c_[0.45 * (d - b), 0.65 * (r - b)]
    shared = np.c_[temperature, mix]
    later = timing[:, None] * 0.65
    trust = np.c_[shared, shared * later]
    channel = np.c_[trust, 0.30 * (inferred - r), 0.32 * enemy, 0.32 * victim, 0.4 * helper]
    weight = np.array([0.25, 0.8, 0.8, 0.5, 0.5])

    def correction(block):
        return np.c_[temperature, block * weight]

    current = correction(p[:, 7:12])
    cliff = correction(p[:, 12:17])
    pulse = np.c_[temperature, (p[:, 12] - p[:, 7]) * 0.25]
    return b, dict(
        stale=np.c_[temperature, 0.25 * p[:, 23]],
        wrong=np.c_[temperature, 0.25 * p[:, 24]],
        dynamic=np.c_[pulse, 0.25 * p[:, 7]],
        pulse=pulse,
        ratio=correction(p[:, 12:17] * np.array([1, 0, 0, 0, 0])),
        flat=correction(p[:, 7:12] * np.array([1, 0, 0, 0, 0])),
        finish=correction(p[:, 12:17] * np.array([0, 1, 1, 1, 1])),
        force=np.c_[temperature, p[:, 22] * 0.5],
        count=correction(p[:, 17:22]),
        current=current,
        cliff=cliff,
        combined=np.c_[trust, p[:, 12:17] * weight],
        temperature=temperature,
        global_mix=shared,
        trust=trust,
        channel=channel,
        mix=mix,
    )


def solve(t, z, split, initial):
    frame = t["frame"]
    series = frame.series.to_numpy()
    y = t["win"].astype(float)
    result = {}
    coeffs = []
    for ta, tb in t["folds"][split]:
        tr = ta[t["group"]]
        te = tb[t["group"]]
        assert not np.intersect1d(t["group"][tr], t["group"][te]).size
        if split != "maps":
            assert not np.intersect1d(series[tr], series[te]).size
        p = project(z, tr, te)
        inner = np.full((tr.size, p.shape[1]), np.nan)
        groups = np.random.default_rng(16).permutation(np.unique(series[tr]))
        for part in np.array_split(groups, 3):
            check = tr & np.isin(series, part)
            fit = tr & ~check
            assert check.any() and not np.intersect1d(series[fit], series[check]).size
            inner[check] = project(z, fit, check)
        assert np.isfinite(inner[tr]).all() and np.isnan(inner[~tr]).all()
        center = inner[tr, 4:7].mean(0)
        b, x = adjust(inner[tr], initial[tr], center)
        base, v = adjust(p, initial[te], center)
        bank = dict(beyond=p[:, 0], rescue=p[:, 1], direct=p[:, 2], inferred=p[:, 3], half=(p[:, 0] + p[:, 2]) * 0.5)
        for k in x:
            coef = update(x[k], y[tr], b)
            bank[k] = expit(base + v[k] @ coef)
            if k == "ratio":
                coeffs.append(coef[:3] * np.array([0.12, 0.12, 0.25]) + np.array([0, 1, 0]))
        bank["damp"] = expit(0.5 * (logit(bank["ratio"]) + base))
        for k, value in bank.items():
            result.setdefault(k, np.full(len(y), np.nan))[te] = value
    if split == "strict":
        print("median Ratio", np.median(coeffs, axis=0), flush=True)
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def diagnostic(y, p):
    x = np.c_[np.ones(len(y)), logit(p)]
    w = np.array([0.0, 1.0])
    for _ in range(10):
        q = expit(x @ w)
        w += np.linalg.solve(x.T @ (x * (q * (1 - q))[:, None]), x.T @ (y - q))
    return w[1]


def report(rows, split, name, frame, y, bank):
    w = np.ones(len(y)) / len(y)
    p = {k: np.clip(v, 1e-6, 1 - 1e-6) for k, v in bank.items()}
    bv = {k: (v - y) ** 2 for k, v in p.items()}
    ll = {k: -np.log(np.where(y > 0, v, 1 - v)) for k, v in p.items()}
    pairs = [("beyond", k) for k in p if k != "beyond"] + [
        (k, "trust") for k in ("direct", "temperature", "global_mix", "mix")
    ]
    pairs.extend(
        [
            ("temperature", "cliff"),
            ("current", "cliff"),
            ("cliff", "combined"),
            ("flat", "ratio"),
            ("cliff", "count"),
            ("ratio", "cliff"),
        ]
    )
    pairs.extend([(k, "ratio") for k in ("stale", "wrong", "temperature", "pulse")])
    if name != "all" and split != "strict":
        pairs = [(a, b) for a, b in pairs if b in ("ratio", "trust", "damp")]

    def summary(values):
        return intervals(frame, w, np.column_stack([values[a] - values[b] for a, b in pairs]))

    bc, lc = summary(bv), summary(ll)
    for j, (a, b) in enumerate(pairs):
        c = calibrate(y, p[b], w)
        rows.append(
            dict(
                split=split,
                scope=name,
                ref=a,
                model=b,
                n=len(y),
                series=frame.series.nunique(),
                brier=bv[b].mean(),
                baseline=bv[a].mean(),
                gain=(bv[a] - bv[b]).mean(),
                low=bc["series_low"][j],
                high=bc["series_high"][j],
                omit_low=bc["series_omit_min"][j],
                up=bc["series_up"][j],
                logloss=ll[b].mean(),
                ref_log=ll[a].mean(),
                log_gain=(ll[a] - ll[b]).mean(),
                log_low=lc["series_low"][j],
                log_high=lc["series_high"][j],
                observed=y.mean(),
                mean=c["mean"],
                bias=c["bias"],
                ece=c["ece10"],
                ref_ece=calibrate(y, p[a], w)["ece10"],
                slope=diagnostic(y, p[b]),
                ref_slope=diagnostic(y, p[a]),
                mistakes=np.sum((p[b] > 0.5) != y),
                ref_mistakes=np.sum((p[a] > 0.5) != y),
            )
        )


def main():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 16)
    x, pub, moves, buy = features(t, d)
    fate, _ = events(t, raw)
    y = t["win"].astype("f")
    z = x, np.c_[x, pub], moves[0], buy, y, fate, t["other"], extra_deaths(t, raw), moves[1], moves[2]
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    phase = np.full(len(y), -1.0)
    phase[init] = 1.0
    masks = dict(all=np.ones(len(y), bool), first=phase > 0, later=phase < 0)
    rows = []
    # Sensitivity to within-series transfer across different maps.
    series = t["frame"].series.to_numpy()[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(series, series[b]), b) for a, b in t["folds"]["maps"]]
    for split in t["folds"]:
        bank = solve(t, z, split, phase)
        scores = {k: round(float(((v - y) ** 2).mean()), 8) for k, v in bank.items()}
        print(split, scores, flush=True)
        reference = dict(strict=0.16463462, teams=0.1625806, maps=0.1645517)
        if split in reference:
            assert abs(scores["beyond"] - reference[split]) < 1e-6
        for key, m in masks.items():
            report(
                rows,
                split,
                key,
                t["frame"].iloc[m].reset_index(drop=True),
                y[m].astype(float),
                {k: p[m] for k, p in bank.items()},
            )
    pd.DataFrame(rows).to_csv(OUT / "hematitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
