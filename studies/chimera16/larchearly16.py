"""Landmark and round-balanced forecasts have different sampling laws.

An equal-round score gives each sampled pause weight 1/N within its
round. At a single fixed clock, a surviving round supplies one observation.
Estimate that sampling tilt for each possible 15 s outcome and winner using
only historical rounds inside each training fold. Never count later held
pauses for forecasts. The original series balancing is retained for reports.

For an unweighted reference, multiply predicted joint masses by the
estimated conditional mean weight and normalize. For the inverse, divide
the round-balanced forecast by those means. Both directions are approximate.
The 'clock' policy corrects the weighted tree using historical outcomes,
position, movement and contact features. Pool the resulting T-win estimate
with the unweighted one at the first pause, and a phase-only correction
thereafter. Its later resolution forecast uses Passage plant probability
and the uniformly fitted CPU no-plant conditional. 'prefix' multiplies that
law by estimated historical first-30-second weights.

For 'review', pool the previous resolution law geometrically with a
clock-only heuristic, one more recorded pause on a resolution within 15 s
or eight more on a continuation. The log odds gap between a planted and
continuing win is held fixed when reconciling joint probabilities, clipping
the win margin only where the terminal probabilities require it. Baseline
'prior' and 'raw' are these reconciliations of the earlier pairs of
marginal forecasts, not pre-existing joint forecasts.

The schedules and pooling choices follow comparison on these overlapping
development forecasts. No independent confirmation. A forecasting policy
must be chosen before the round based on the sampling process, never on
its observed length or eventual outcome.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from jettyearly16 import poisson
from keelearly16 import solve
from order16 import weights
from passagegrid16 import read
from scipy.special import expit, logit
from tidetail16 import intervals

# Joint state index: two winners within continuation and plant, CT end, T end.
COL = np.array([0, 0, 1, 1, 2, 3])
WIN = np.arange(6) % 2
LINK = np.eye(4)[COL]


def source(split):
    return OUT / f"larchearly-{split}-local.npz"


def ratios(p):
    return p / p.sum(1, keepdims=True)


def odds(p):
    return logit(p.clip(1e-8, 1 - 1e-8))


def inputs():
    d = development()[0]
    t = read()
    r = t["r"]
    n = len(r)
    frame = d.iloc[r].reset_index(drop=True)
    age = frame.seconds.to_numpy()
    assert ((age >= 10) & (age <= 110) & (age % 5 == 0)).all()
    outcome = t["y15"] - (t["y15"] >= 2)
    result = frame.win.to_numpy(int)
    joint = np.where(outcome < 2, 2 * outcome + result, 2 + outcome)
    np.testing.assert_array_equal(joint % 2, result)
    np.testing.assert_array_equal(COL[joint], outcome)
    order = frame.groupby(["series", "demo", "round"])
    start = order.cumcount().to_numpy() == 0
    assert (order.seconds.diff().dropna() > 0).all()
    with np.load(OUT / "breachfield-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        state = f["state"]
        route = f["route"]
        motion = f["velocity"]
    with np.load(OUT / "triggergrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        gun = f["basic"]
    k = (age - 5) / 5
    phase = np.c_[np.ones(n), age / 100, (age / 100) ** 2, np.exp(-age / 20)]
    # Clock phase and depletion determine how much uncertainty
    # remains in a round's possible number of eligible clocks.
    live = state[:, 3:5]
    size = np.c_[live / 5, live.min(1) / 5, live == 1, live.sum(1) / 10, (10 - live.sum(1)) * age / 800]
    history = np.c_[state[:, 5:], route, motion, gun]
    return dict(
        frame=frame,
        r=r,
        age=age,
        outcome=outcome,
        result=result,
        joint=joint,
        first=start,
        k=k,
        phase=phase,
        roster=np.c_[phase, size],
        history=history,
        base=t["base"],
    )


def fit_fold(z, a, b):
    # No held round identifiers enter training-size grouping.
    train = z["frame"].iloc[a].copy()
    lengths = train.groupby(["series", "demo", "round"]).seconds.transform("size").to_numpy()
    inv = 1.0 / lengths
    y = z["result"][a]
    c = z["joint"][a]
    age = z["age"]
    k = z["k"]
    out = {}
    # Historical table by elapsed clock. The sparse plant or end
    # strata borrow the pooled event frequency from the same clock.
    code = ((age - 10) // 5).astype(int)

    def grouped(g):
        num = np.bincount(g, inv, minlength=21 * 6)
        den = np.bincount(g, minlength=21 * 6)
        return num.reshape(21, 6), den.reshape(21, 6)

    num, den = grouped(code[a] * 6 + c)
    anchor = np.zeros_like(num)
    for ids in [[0, 1], [2, 3, 4, 5]]:
        mean = (num[:, ids].sum(1) + 0.5 / np.arange(2, 23)) / (den[:, ids].sum(1) + 0.5)
        anchor[:, ids] = mean[:, None]
    out["phase"] = anchor[code[b]]
    out["table"] = ((num + 50 * anchor) / (den + 50))[code[b]]
    # Nominal regular-grid sensitivity. An endpoint within 15 s usually
    # permits at most two more pauses, a continuation at least three.
    old = np.minimum(21, k[b] + 1)
    ongoing = np.minimum(21, k[b] + 8)
    out["schedule"] = 1 / np.column_stack([ongoing, ongoing, old, old, old, old])
    # Estimate the duration in the high-variance continuation state.
    # Multiply by a fixed 15 to keep fitted responses on a unit scale.
    for key in ["roster", "pressure"]:
        x = z["roster"]
        if key == "pressure":
            h = z["history"]
            variation = (h - h[a].mean(0)) / h[a].std(0).clip(0.12)
            x = np.c_[x, 0.12 * variation.clip(-4, 4)]
        time = out["table"].copy()
        for j in (0, 1):
            ix = c == j
            coef = poisson(x[a][ix], inv[ix] * 15, 8.0)
            mu = np.exp(x[b] @ coef) / 15
            time[:, j] = mu.clip(1 / 21, 1 / np.minimum(21, k[b] + 3))
        out[key] = time
    # A separate target for a review of only the first 30 s. Learn
    # E[1/N_prefix|state] from training rounds, using actual eligible
    # prefix counts (including when a demo missed a clock). No test
    # prefix count is supplied to any prediction.
    train["within"] = train.seconds <= 30
    m = train.groupby(["series", "demo", "round"]).within.transform("sum").to_numpy()
    pref = 1.0 / m.clip(min=1)
    # Beyond 30 s this forecast is undefined; keep its multiplier
    # neutral and never score the prefix rule on those rows alone.
    pre = age[a] <= 30
    group = code[a] * 6 + c
    hit = np.bincount(group[pre], pref[pre], minlength=21 * 6).reshape(21, 6)
    nb = np.bincount(group[pre], minlength=21 * 6).reshape(21, 6)
    base = np.full_like(hit, 0.2)
    base[:, 2:] = np.maximum(0.2, anchor[:, 2:])
    out["prefix"] = ((hit + 25 * base) / (nb + 25))[code[b]]
    out["prefix"][age[b] > 30] = 1.0
    # Evaluate direct clock and survivor conditioning without the
    # intermediate tree for comparison.
    for name in ["phase", "roster"]:
        model = z[name]
        params = [poisson(model[a][y == j], inv[y == j] * 15, 8.0) for j in (0, 1)]
        out["shift_" + name] = (model[b] @ (params[1] - params[0])).clip(-1, 1)
    # A matched landmark regression fit on the first eligible record
    # in each historical round. Use the same state design as the all-clock fit.
    x = z["base"]
    idx = a & z["first"]
    theta = solve(x[idx], z["result"][idx], np.ones(idx.sum()), 16)
    out["landmark"] = x[b] @ theta[:-1] + theta[-1]
    return out


def fit(z, split):
    r = z["r"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        train, test = f[split + "_train"], f[split + "_test"]
    use = test.any(0)
    np.testing.assert_array_equal(test.sum(0), use)
    group = z["frame"].series.to_numpy()
    out = {}
    for a, b in zip(train, test, strict=True):
        assert not (a & b).any() and not (set(group[a]) & set(group[b]))
        for k, v in fit_fold(z, a, b).items():
            if k not in out:
                out[k] = np.full((use.sum(), *v.shape[1:]), np.nan)
            out[k][b[use]] = v
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez_compressed(source(split), r=r[use], **out)


def joint(q, v, p):
    # Keep the four resolution masses and the plant / continuing value
    # odds ratio. Reconcile the given total only within physical bounds.
    m = q[:, :2]
    lower = q[:, 3]
    upper = lower + m.sum(1)
    target = p.clip(lower, upper) - lower
    sh = np.zeros(len(q))
    logits = odds(v)
    for _ in range(24):
        chance = expit(logits + sh[:, None])
        rem = target - (m * chance).sum(1)
        if abs(rem).max() < 1e-8:
            break
        fisher = (m * chance * (1 - chance)).sum(1)
        sh += (rem / fisher.clip(min=1e-12)).clip(-4, 4)
    paired = np.stack([m * (1 - chance), m * chance], 2)
    full = np.c_[paired.reshape(len(m), 4), q[:, 2:]]
    np.testing.assert_allclose(full @ LINK, q, atol=1e-8)
    np.testing.assert_allclose(full @ WIN, p.clip(lower, upper), atol=1e-7)
    return full


def predict(z, split):
    with np.load(source(split)) as f:
        offset = dict(f)
    r = offset["r"]
    idx = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(r, z["r"][idx])
    age = z["age"][idx]
    with np.load(OUT / f"keelearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        p = {
            k: f[k]
            for k in [
                "weighted_direction",
                "both200",
                "state",
                "natural",
                "no_offset",
                "passage",
                "close_graft",
                "graft",
                "no_offset_close",
                "weighted_state",
            ]
        }
        q = dict(graft=f["grafted"], round=f["resolution"])
    with np.load(OUT / f"keelearly-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        q["passage"] = f["joint"]
        value = {}
        for name in ["round", "natural"]:
            pair = f[name + "_gun"][:, :, None] * f[name + "_flow"]
            marginal = pair.sum(1)
            if name == "natural":
                q[name] = marginal
            price = (pair * f[name + "_price"]).sum(1)
            value[name] = (price / marginal.clip(min=1e-10))[:, :2]
    # Use unweighted training exposure for the reference at a given
    # live pause. Preserve the same underlying carrier and fight terms.
    p["live"] = p["no_offset"]
    w = p["close_graft"]
    raw = p["live"]

    def bridge(plant, other):
        a = (1 - plant[:, 1:2]) / (1 - other[:, 1:2]).clip(min=1e-10)
        out = other * a
        out[:, 1] = plant[:, 1]
        return out

    q["live"] = bridge(q["passage"], q["natural"])
    rawlaw = joint(q["live"], value["natural"], raw)
    weighted = joint(q["graft"], value["round"], w)
    for scheme in ("phase", "table", "schedule", "roster", "pressure"):
        scale = offset[scheme]
        scaled = ratios(rawlaw * scale)
        fixed = ratios(weighted / scale)
        q["forward_" + scheme] = scaled @ LINK
        q["inverse_" + scheme] = fixed @ LINK
        q["held_" + scheme] = bridge(q["passage"], q["inverse_" + scheme])
        q["scaled_" + scheme] = bridge(q["passage"], q["forward_" + scheme])
        p["forward_" + scheme] = scaled @ WIN
        p["inverse_" + scheme] = fixed @ WIN
    for scheme in ("phase", "roster"):
        v = offset["shift_" + scheme]
        p["undo_" + scheme] = expit(odds(w) - v)
        p["add_" + scheme] = expit(odds(raw) + v)
    phase = expit((32.5 - age) / 5)
    p["switch"] = np.where(age <= 30, raw, w)
    p["fade"] = expit(phase * odds(raw) + (1 - phase) * odds(w))
    p["landmark"] = np.where(z["first"][idx], expit(offset["landmark"]), raw)
    p["prior"] = np.where(z["first"][idx], p["natural"], raw)
    # Live-clock sensitivity: average two estimates of the winner
    # correction. The second uses only phase instead of the full tree.
    p["pooled"] = (p["inverse_pressure"] + p["undo_phase"]) / 2
    p["pooled_live"] = (p["inverse_pressure"] + raw) / 2
    p["damped"] = (p["inverse_pressure"] + w) / 2
    p["onset"] = np.where(z["first"][idx], p["pooled_live"], p["pooled"])
    p["limited"] = np.where(age <= 30, p["pooled"], w)
    p["partial"] = 0.5 * (p["limited"] + w)
    q["splice"] = np.where(z["first"][idx, None], q["inverse_pressure"], q["live"])
    q["half"] = ratios(np.sqrt(q["graft"] * q["live"]))
    q["ramp"] = ratios(q["inverse_pressure"] ** 0.25 * q["graft"] ** 0.75)
    q["pulse"] = np.where(z["first"][idx, None], q["inverse_pressure"], q["half"])
    q["dual"] = np.where(age[:, None] <= 15, q["inverse_pressure"], q["live"])
    q["safe"] = np.where(z["first"][idx, None], q["inverse_pressure"], q["graft"])
    q["semi"] = np.where(z["first"][idx, None], q["inverse_pressure"], q["ramp"])
    # Recombine the estimates into physically compatible margins.
    # If the no-plant terminal chance alone exceeds a side's forecast,
    # the minimum consistent probability of victory is that terminal mass.
    clock = joint(q["splice"], value["natural"], p["onset"])
    p["clock"] = clock @ WIN
    q["clock"] = clock @ LINK
    # A prespecified collection cutoff is distinct from stopping at
    # a plant or a win. Transfer to a first-30-second window by the
    # expected inverse size of the historical prefix, per branch.
    prefix = ratios(clock * offset["prefix"])
    p["prefix"] = prefix @ WIN
    q["prefix"] = prefix @ LINK
    # Partial interpolation for comparison only. This same bank can
    # be queried using a duration-weighted review or a live timestamp.
    q["review"] = ratios(np.sqrt(q["graft"] * q["forward_schedule"]))
    review = joint(q["review"], value["round"], w)
    p["review"] = review @ WIN
    q["review"] = review @ LINK
    # Incorrectly invert the exposure for T and CT conditional on
    # continuation, keeping the physical clock and all other inputs fixed.
    shifted = offset["pressure"][:, [1, 0, 3, 2, 5, 4]]
    p["wrong"] = ratios(weighted / shifted) @ WIN
    p["reverse"] = ratios(weighted * offset["pressure"]) @ WIN
    q["wrong"] = ratios(weighted / shifted) @ LINK
    q["reverse"] = ratios(weighted * offset["pressure"]) @ LINK
    for f in [clock, prefix, review]:
        np.testing.assert_allclose(f.sum(1), 1, atol=1e-7)
        assert f.min() > -1e-9
    return idx, p, q, dict(clock=clock, prefix=prefix, review=review, raw=rawlaw, prior=weighted)


def evaluate(z, split):
    idx, p, q, j = predict(z, split)
    frame = z["frame"].iloc[idx].reset_index(drop=True)
    age = z["age"][idx]
    n = len(idx)
    y = z["result"][idx]
    target = np.eye(4)[z["outcome"][idx]]
    state = np.eye(6)[z["joint"][idx]]
    assert all(np.isfinite(v).all() for v in [*p.values(), *q.values()])
    assert all(v.min() >= -1e-7 and v.max() <= 1 + 1e-7 for v in p.values())
    for v in q.values():
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-7)
    for k in ("clock", "review", "prefix"):
        np.testing.assert_allclose(j[k] @ LINK, q[k])
        np.testing.assert_allclose(j[k] @ WIN, p[k])
    np.savez_compressed(
        OUT / f"larchearly-{split}-pred-local.npz",
        r=z["r"][idx],
        **p,
        **{"resolution_" + k: v for k, v in q.items()},
        **{"joint_" + k: v for k, v in j.items()},
    )
    rows = []

    def emit(name, law, truth, pairs, scope, mode, sel):
        # All reporting masks are defined with the pause already available.
        sub = frame.iloc[sel]
        weight = weights(sub) if mode == "round" else np.full(len(sub), 1 / len(sub))
        keys = {key for pair in pairs for key in pair}

        def loss(v):
            if name == "log":
                return -np.log(np.where(truth, v, 1 - v).clip(min=1e-12))
            return ((v - truth) ** 2).reshape(n, -1).sum(1)

        scores = {k: loss(law[k])[sel] for k in keys}
        first = np.column_stack([scores[a] for a, b in pairs])
        last = np.column_stack([scores[b] for a, b in pairs])
        diff = first - last
        stats = intervals(sub, weight, diff)
        if scope in ("all", "first", "prefix30"):
            event = intervals(sub.assign(series=sub.event), weight, diff)
            stats.update(event_low=event["series_low"], event_high=event["series_high"])
        stats.update(base=weight @ first, score=weight @ last, gain=weight @ diff)
        for i, (a, b) in enumerate(pairs):
            calibration = {}
            if truth.ndim == 1:
                bucket = np.clip((law[b][sel] * 10).astype(int), 0, 9)
                calibration = dict(
                    before=weight @ law[a][sel],
                    prediction=weight @ law[b][sel],
                    observed=weight @ truth[sel],
                    ece=abs(np.bincount(bucket, weights=weight * (law[b][sel] - truth[sel]))).sum(),
                )
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    weighting=mode,
                    task=name,
                    ref=a,
                    model=b,
                    n=len(sub),
                    **calibration,
                    **{k: v[i] for k, v in stats.items()},
                )
            )

    def contrasts(bank, ref):
        cases = [(ref, k) for k in bank if k != ref and k != "prefix"]
        cases.extend(
            [
                (k, "clock")
                for k in ("passage", "natural", "live", "inverse_pressure", "inverse_phase", "wrong", "reverse")
            ]
        )
        if ref == "close_graft":
            cases.extend(
                [
                    (k, "clock")
                    for k in (
                        "weighted_direction",
                        "both200",
                        "pooled",
                        "pooled_live",
                        "undo_phase",
                        "landmark",
                        "switch",
                    )
                ]
            )
        else:
            cases.extend(
                [(k, "review") for k in ("passage", "live", "natural", "forward_schedule", "forward_pressure")]
            )
        return list(dict.fromkeys(cases))

    win = contrasts(p, "close_graft")
    res = contrasts(q, "graft")
    compact_win = [
        ("close_graft", k) for k in ("clock", "inverse_pressure", "pooled", "live", "undo_phase", "passage", "review")
    ]
    compact_win.extend(
        [(k, "clock") for k in ("passage", "live", "both200", "weighted_direction", "pooled", "inverse_pressure")]
    )
    compact_res = [("graft", k) for k in ("clock", "live", "review", "inverse_pressure", "passage")]
    compact_res.extend([(k, "clock") for k in ("passage", "live", "natural")])
    masks = dict(
        all=idx >= 0,
        first=z["first"][idx],
        fixed10=age == 10,
        prefix30=age <= 30,
        fixed15=age == 15,
        fixed30=age == 30,
        fixed45=age == 45,
        fixed75=age == 75,
    )
    for scope, sel in masks.items():
        for mode in ["round", "clock"] if scope == "all" else ["round"]:
            detailed = scope in ("all", "first", "prefix30")
            win_checks = win if detailed else compact_win
            res_checks = res if detailed else compact_res
            joint_checks = [("prior", "clock"), ("prior", "review"), ("raw", "clock"), ("clock", "review")]
            if scope == "prefix30":
                win_checks = win_checks + [("close_graft", "prefix"), ("clock", "prefix"), ("live", "prefix")]
                res_checks = res_checks + [("graft", "prefix"), ("clock", "prefix"), ("live", "prefix")]
                joint_checks = joint_checks + [("prior", "prefix"), ("clock", "prefix")]
            emit("win", p, y, win_checks, scope, mode, sel)
            emit("resolution", q, target, res_checks, scope, mode, sel)
            emit("joint", j, state, joint_checks, scope, mode, sel)
            if detailed:
                emit("log", p, y, compact_win, scope, mode, sel)
                for name, cols in dict(plant=[1], end=[2, 3], ct_end=[2], t_end=[3]).items():
                    binary = {k: v[:, cols].sum(1) for k, v in q.items()}
                    emit(name, binary, target[:, cols].sum(1), compact_res, scope, mode, sel)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    z = inputs()
    if args.split:
        fit(z, args.split)
        return
    if not args.score:
        for split in SPLITS:
            fit(z, split)
    report = pd.DataFrame([row for split in SPLITS for row in evaluate(z, split)])
    report.to_csv(OUT / "larchearly.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
