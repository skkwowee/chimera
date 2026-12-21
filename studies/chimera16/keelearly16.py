"""Weighted progression from five-second gun losses to fifteen-second resolution.

Every fit uses only the outer training series, with each historical preplant
pause weighted by the reciprocal number of eligible pauses in its round.
The weights are normalized within each fitted task. No eventual duration,
casualty, plant or end enters an input. Predictions marginalize over all
branches, including at early clocks. All splits overlap development.

'round' estimates every stage with weighted CPU models. 'natural' uses
the identical models with uniform training weights. 'adjusted' applies
the change in the six casualty probabilities as a likelihood ratio on
the earlier neural first-kill forecast integrated over follow-ups.
'separate' keeps marginal resolution and casualty distributions but
removes their dependence when averaging win payoffs. 'close_ramp'
modifies the earlier jettyearly round logits with the change in expected
no-plant terminal value and a fitted-offset multiplier of 1.25 when at
least 45 seconds remain, decreasing linearly to zero at the deadline.
'graft' keeps the old plant probability and the new conditional
resolution given no plant, after seeing the plant-only comparison.
These choices were explored on the same development data.

The next two opposing gun victims are reduced to six counts. A separate
conditional model estimates plant, end without plant, and the side winning
on a no-plant end. The final model fits T win given the other outcomes.
A plant can precede a wipe. Without a plant, eliminating the opposing team
ends the round. A return means any opposing second gun loss in the window,
including another fight. Results are exploratory.
"""

import argparse
import time

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import MASK, grid
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from order16 import weights
from passagegrid16 import read
from scipy.optimize import minimize
from scipy.special import expit, logit
from tidetail16 import intervals
from volleygrid16 import read as gun

# Numbers of T, CT gun victims in the next five seconds, capped at two total.
CASES = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])
# First-killer state order in jettyearly. T first implies a CT victim.
COLLAPSE = np.eye(6)[[0, 2, 1, 5, 3, 4, 4, 4, 4]]
NONE = np.zeros((1, 6))
NONE[0, 0] = 1


def path(split):
    return OUT / f"keelearly-{split}-local.npz"


def odds(x):
    return logit(x.clip(1e-7, 1 - 1e-7))


def inputs():
    t = read()
    r = t["r"]
    n = len(r)
    b = grid()
    f = fields()
    g = gun()
    for d in [b, f, g]:
        np.testing.assert_array_equal(d["r"], r)
    count = f["state"][:, 3:5]
    y5 = MASK[b["code"]].reshape(n, 2, 5).sum(2)
    labels = (CASES[None] == y5[:, None]).all(2)
    np.testing.assert_array_equal(labels.sum(1), 1)
    active = g["k"] >= 0
    second = g["l"] >= 0
    np.testing.assert_array_equal(y5.sum(1), active.astype(int) + second)
    first = (g["k"] < 25).astype(int)
    back = (g["l"] < 25).astype(int)
    # Omit tied ordering from the conditional fits. Any-kill incidence
    # and final count scoring still cover every pause.
    mark = t["y15"]
    plant = np.isin(mark, [1, 2])
    end = mark >= 3
    won = t["win"].astype(float)
    np.testing.assert_array_equal(won[end], (mark == 4)[end])
    left = t["left"]
    expiring = left <= 15
    assert (end | plant | ~expiring).all()
    label = count - y5
    assert not (label < 0).any()
    wiped = label.min(1) <= 0
    assert (end[wiped] | plant[wiped]).all()
    np.testing.assert_array_equal(won[wiped & ~plant], (label[:, 1] == 0)[wiped & ~plant])
    outcome = np.eye(4)[np.select([plant, end], [1, 2 + won.astype(int)], default=0)]
    with np.load(OUT / "triggergrid-local.npz") as f0:
        np.testing.assert_array_equal(r, f0["r"])
        hazard = f0["clock"]
    with np.load(OUT / "passagerace-local.npz") as f0:
        np.testing.assert_array_equal(r, f0["r"])
        race = f0["x"]
    with np.load(OUT / "edgeboard-local.npz") as f0:
        np.testing.assert_array_equal(r, f0["r"])
        s = f0["state"]
        valid = f0["valid"]
        aim = s[:, :, 2] * valid
        ready = aim * s[:, :, 16]
        local = s[:, :, 0]
        line = s[:, :, 9]
        peek = np.maximum(f0["forward"][:, :, 0], f0["side"][:, :, :2].max(2))
        firing = f0["cue"][:, :, 0]
        focus = (local + line + peek) * ready
        danger = np.stack(
            [
                aim,
                ready,
                local * valid,
                local * aim,
                line * aim,
                line * ready,
                peek * aim,
                peek * ready,
                focus,
                firing * focus,
                (1 - s[:, :, 19]) * focus,
                s[:, :, 20] * focus,
                s[:, :, 24] * valid,
                s[:, :, 13] * valid,
                s[:, :, 15] * focus,
                local * ready,
            ],
            axis=2,
        )
        d = danger.reshape(n, 2, 25, -1)
        pooled = np.concatenate([d.max(2), d.sum(2)], axis=2)
        contest = np.c_[pooled[:, 0] - pooled[:, 1], pooled.max(1)]
    # Raw design dimensions kept small for low-priority CPU refits.
    state = f["state"]
    route = f["route"]
    end_context = t["end"]
    phase = np.c_[np.exp(-left / 15), count, 1 / count, expiring]
    intensity = np.c_[hazard, phase]
    direction = np.c_[contest, state, end_context[:, :19]]
    race_state = np.c_[state, route, end_context, race]
    plant_state = np.c_[race_state, f["velocity"], f["face"], f["lane"]]
    # Each candidate casualty count changes the remaining balance, the
    # relative value of a one-player advantage and the last-player status.
    diff = count[:, None] - CASES
    post = np.maximum(diff, 0)
    lost = np.broadcast_to(CASES, post.shape)
    budget = np.exp(-left / 20)[:, None, None]
    change = np.concatenate(
        [
            2.0 * lost,
            2.0 * (post == 0),
            post == 1,
            lost / (count[:, None]),
            lost * budget,
            np.broadcast_to(np.eye(6)[None, :, 1:], (n, 6, 5)),
        ],
        axis=2,
    ).astype("f")
    return dict(
        r=r,
        y=won,
        case=labels.argmax(1),
        target=outcome,
        count=count,
        one=active,
        two=second,
        first=first,
        next=back,
        unique=~g["alt"],
        eligible=~g["last"],
        plant=plant,
        end=end,
        expire=expiring,
        wipe=wiped,
        shift=change,
        intensity=intensity,
        direction=direction,
        plant_x=plant_state,
        end_x=race_state,
        value=t["base"],
        clock=left,
    )


def normalize(features, a):
    train = features[a]
    mean = train.mean(0)
    sd = train.std(0).clip(0.08)
    return np.ascontiguousarray(np.clip((features - mean) / sd, -5, 5), dtype="f")


def solve(x, y, wt, ridge):
    # Ridge logistic with an unpenalized intercept. Float32 dot products
    # and a double-precision loss and optimizer for these small CPU fits.
    x = np.ascontiguousarray(x, dtype="f")
    y = y.astype(float)
    w = wt / wt.mean()
    p0 = logit(np.average(y, weights=w))
    assert np.isfinite(p0)
    k = len(y)

    def obj(v):
        p = (x @ v[:-1].astype("f")).astype(float) + p0 + v[-1]
        delta = w * (expit(p) - y)
        value = w @ (np.logaddexp(0, p) - y * p) + 0.5 * ridge * (v[:-1] @ v[:-1])
        slope = np.r_[delta.astype("f") @ x + ridge * v[:-1], delta.sum()]
        return value / k, slope / k

    res = minimize(
        obj, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=120, gtol=2e-5, ftol=1e-9)
    )
    assert np.max(abs(res.jac)) < 0.002, (res.message, np.max(abs(res.jac)))
    res.x[-1] += p0
    return res.x


def casualty(z, x, a, b, w):
    count = z["count"]
    one, two = z["one"], z["two"]
    first, other = z["first"], z["next"]
    unique = one & z["unique"]
    more = unique & z["eligible"] & (count[np.arange(len(a)), first] > 1)

    def fit(design, mask, target, penalty, response=False):
        tr = a & mask
        cov = design[tr]
        if response:
            cov = np.c_[cov, 4 * first[tr]]
        co = solve(cov, target[tr], w[tr], penalty)
        raw = design[b] @ co[: design.shape[1]] + co[-1]
        if response:
            return expit(raw[:, None] + 4 * co[-2] * np.array([0, 1]))
        return expit(raw)

    # first=1: T kills a CT, first=0: CT kills a T.
    q = fit(x["intensity"], a, one, 180)
    t = fit(x["direction"], unique, first, 190)
    m = fit(x["intensity"], more, two, 140, True)
    side = fit(x["direction"], more & two, other, 140, True)
    m[count[b] <= 1] = 0
    mass = np.column_stack([q * (1 - t), q * t])
    both = mass * m
    singles = mass - both
    p = np.column_stack(
        [
            1 - q,
            singles,
            both[:, 0] * (1 - side[:, 0]),
            both[:, 0] * side[:, 0] + both[:, 1] * (1 - side[:, 1]),
            both[:, 1] * side[:, 1],
        ]
    )
    validate(p, count[b])
    return p


def validate(p, count):
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-7)
    assert p.min() >= -1e-7
    assert not (p[(count[:, None] < CASES).any(2)] > 1e-7).any()


def outcome(z, x, a, b, w):
    # All branch indices on the fitted side refer to training records.
    # At prediction, score all six branches in the same order.
    info = z["shift"]
    plant = z["plant"]
    end = z["end"]
    remain = (z["count"][b, None] - CASES) <= 0
    wiped = remain.any(2)

    def prob(design, target, mask, ridge, link=False):
        ids = np.flatnonzero(a & mask)
        train = np.c_[design[ids], info[ids, z["case"][ids]]]
        if link:
            train = np.c_[train, 3 * plant[ids]]
        theta = solve(train, target[ids], w[ids], ridge)
        k = design.shape[1]
        loc = (design[b] @ theta[:k] + theta[-1])[:, None]
        value = loc + info[b] @ theta[k : k + info.shape[2]]
        if link:
            return np.stack([expit(value), expit(value + 3 * theta[-2]), np.zeros_like(value), np.ones_like(value)], 2)
        return expit(value)

    take = prob(x["plant_x"], plant, a, 100)
    close = prob(x["end_x"], end, ~plant & ~z["expire"] & ~z["wipe"], 80)
    side = prob(x["end_x"], z["y"], end & ~z["wipe"], 85)
    close[z["expire"][b]] = 1
    close[wiped] = 1
    side[wiped] = remain[:, :, 1][wiped].astype(float)
    done = (1 - take) * close
    late = np.stack([(1 - close) * (1 - take), take, done * (1 - side), done * side], 2)
    value = prob(z["value"], z["y"], ~end, 25, True)
    np.testing.assert_allclose(late.sum(2), 1)
    return late, value


def prior(split, r, count):
    with np.load(OUT / f"jettyearly-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        pressure = f["branch"] @ COLLAPSE
    validate(pressure, count)
    with np.load(OUT / f"jettyearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        previous = {
            k: f[k]
            for k in (
                "weighted_direction",
                "weighted",
                "both200",
                "passage",
                "weighted_passage",
                "weighted_state",
                "state",
            )
        }
    with np.load(OUT / f"passageflow-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        previous["joint"] = f["full"]
    return pressure, previous


def build(z, d, split):
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        train, test = f[split + "_train"], f[split + "_test"]
    use = test.any(0)
    assert (test.sum(0) == use).all()
    r = z["r"][use]
    frame = d.iloc[z["r"]]
    names = frame.series.to_numpy()
    pressure, prior_win = prior(split, r, z["count"][use])
    data = {}
    for j, (a, b) in enumerate(zip(train, test, strict=True)):
        assert not set(names[a]) & set(names[b])
        part = frame.iloc[a]
        size = part.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()
        wt = np.ones(len(a))
        wt[a] = 1.0 / size
        ids = b[use]
        x = {k: normalize(z[k], a) for k in ["intensity", "direction", "plant_x", "end_x"]}
        for name, w in (("natural", np.ones(len(a))), ("round", wt)):
            gun = casualty(z, x, a, b, w)
            flow, price = outcome(z, x, a, b, w)
            for label, p in dict(gun=gun, flow=flow, price=price).items():
                key = name + "_" + label
                if key not in data:
                    data[key] = np.zeros((len(r), *p.shape[1:]))
                data[key][ids] = p
        if j % 20 == 0:
            print(split, j, len(train), round(time.perf_counter() - start, 2), flush=True)
    np.savez_compressed(path(split), r=r, neural=pressure, **data, **prior_win)
    print("Done", split, round(time.perf_counter() - start, 2), flush=True)


def estimate(split):
    with np.load(path(split)) as f:
        data = dict(f)
    g = data["natural_gun"]
    h = data["round_gun"]
    neural = data["neural"]
    # Carry the shift in the six class probabilities onto the prior,
    # more detailed first-kill forecast. Conserve its structural zeros.
    ratio = np.divide(h, g, out=np.ones_like(g), where=g > 0)
    shifted = neural * ratio
    shifted /= shifted.sum(1, keepdims=True)
    q = data["round_flow"]
    v = data["round_price"]
    simple = data["natural_flow"]
    old = data["natural_price"]
    prior = data["weighted_direction"]
    direct = odds(data["weighted_state"]) - odds(data["state"])
    trust = odds(prior) - odds(data["weighted_passage"])
    unit = odds(prior) - direct
    sets = dict(natural=g, round=h, neural=neural, adjusted=shifted)
    win = {
        key: data[key]
        for key in (
            "weighted_direction",
            "weighted",
            "both200",
            "passage",
            "weighted_passage",
            "weighted_state",
            "state",
        )
    }
    late = {"passage": data["joint"]}

    def mix(key, prob, flow, pay):
        late[key] = (prob[:, :, None] * flow).sum(1)
        win[key] = (prob[:, :, None] * flow * pay).sum((1, 2))

    mix("natural", g, simple, old)
    mix("round", h, q, v)
    mix("adjusted", shifted, q, v)
    mix("natural_neural", neural, simple, old)
    mix("neural", neural, q, v)
    mix("gun", h, simple, old)
    mix("flow", g, q, old)
    mix("price", g, simple, v)
    mix("late", h, q, old)
    mix("uniform_gun", g, q, v)
    mix("no_loss", NONE, q, v)
    # Exchange casualty sides only when the mirror scenario is legal.
    with np.load(OUT / "pressgrid-local.npz") as f:
        count = f["live"][data["r"]].reshape(-1, 2, 5).sum(2)
    flip = np.array([0, 2, 1, 5, 4, 3])
    valid = (count[:, None] >= CASES).all(2)
    swapped = np.where(valid & valid[:, flip], h[:, flip], h)
    validate(swapped, count)
    mix("swap", swapped, q, v)
    mix("separate", h, late["round"][:, None, :], v)
    mix("joined", shifted, late["adjusted"][:, None, :], v)
    # Hold the earlier plant probability fixed and transfer only the
    # conditional no-plant outcome. The reverse is a control. Group all
    # plant branches and all other branches separately so casualty payoffs
    # given each group are preserved after the mass transfer.
    for key, flow, original in (
        ("graft", late["round"], late["passage"]),
        ("reverse_graft", late["passage"], late["round"]),
    ):
        ratio = (1 - original[:, 1:2]) / (1 - flow[:, 1:2]).clip(min=1e-12)
        late[key] = flow * ratio
        late[key][:, 1] = original[:, 1]
    joint = h[:, :, None] * q
    pay = (joint * v).sum(1) / late["round"].clip(min=1e-12)
    win["graft"] = (late["graft"] * pay).sum(1)
    for name in ("round", "adjusted", "neural", "price", "gun", "flow", "late", "uniform_gun"):
        source = "natural_neural" if name in ("adjusted", "neural") else "natural"
        delta = odds(win[name]) - odds(win[source])
        win["chain_" + name] = expit(odds(win[name]) + trust)
        win["transfer_" + name] = expit(unit + delta)
        win["blend_" + name] = expit(unit + 0.5 * (delta + direct))
        win["mean_" + name] = 0.5 * (win["chain_" + name] + prior)
    for prob in [*late.values(), *sets.values()]:
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
        assert prob.min() >= -1e-9
    assert all(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 for p in win.values())
    return data["r"], win, sets, late


def bridge(win, late, left):
    # The inherited weighted_direction forecast contains a logit shift fitted
    # to round weights. A late surviving preplant has a smaller possible
    # range of remaining lengths. Test progressively shrinking this shift.
    # Schedules and endpoints below follow a development sweep. They are
    # sensitivity checks, not prespecified or independently confirmed.
    prior = win["weighted_direction"]
    bias = odds(prior)
    amount = odds(win["weighted_state"]) - odds(win["state"])

    def settle(probs):
        # Resolve only unplanted terminal outcomes. Keep the prior on
        # all plants or still-running rounds. This is a residual update,
        # not an independent second observation of the same exchange.
        return odds((probs[:, 0] + probs[:, 1]) * prior + probs[:, 3])

    prev = settle(late["passage"])
    new = settle(late["round"])
    update = new - prev
    u = (110 - left) / 105
    factors = dict(
        ramp=1.25 * np.minimum(1, left / 45),
        modest=1.15 * np.minimum(1, left / 35),
        plain=0.35 + 0.8 * np.minimum(1, left / 55),
        cubic=1.25 * (1 - u**3),
        quartic=1.25 * (1 - u**4),
    )
    for name, factor in factors.items():
        h = bias + (factor - 1) * amount
        win["clock_" + name] = expit(h)
        win["close_" + name] = expit(h + 0.5 * update)
    h = bias + (factors["ramp"] - 1) * amount
    win["close"] = expit(bias + 0.5 * update)
    # Early no-change sensitivity motivated by the fixed-clock diagnostics.
    win["delayed"] = np.where(left >= 85, prior, win["close_ramp"])
    win["close_quarter"] = expit(h + 0.25 * update)
    win["close_raw"] = expit(h + 0.5 * (new - settle(late["natural"])))
    win["close_alone"] = expit(h + 0.2 * (new - bias))
    win["close_reverse"] = expit(h - 0.5 * update)
    win["no_offset"] = expit(bias - amount)
    win["no_offset_close"] = expit(bias - amount + 0.5 * (settle(late["natural"]) - prev))
    for name in ("swap", "flow", "gun", "natural", "adjusted", "no_loss", "neural", "graft"):
        win["close_" + name] = expit(h + 0.5 * (settle(late[name]) - prev))
    assert np.all((u >= 0) & (u <= 1))
    return win


def metrics(d, z, split):
    r, win, sets, late = estimate(split)
    idx = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][idx], r)
    frame = d.iloc[r].reset_index(drop=True)
    x = frame.seconds.to_numpy()
    y = frame.win.to_numpy()
    np.testing.assert_array_equal(y, z["y"][idx])
    count = z["count"][idx]
    for q in sets.values():
        validate(q, count)
    obs = z["target"][idx]
    truth = np.eye(6)[z["case"][idx]]
    win = bridge(win, late, z["clock"][idx])
    np.savez_compressed(
        OUT / f"keelearly-{split}-win-local.npz",
        r=r,
        **win,
        counts=sets["round"],
        resolution=late["round"],
        grafted=late["graft"],
    )
    n = len(r)
    rows = []
    byround = frame.groupby(["series", "demo", "round"])
    first = x == byround.seconds.transform("min").to_numpy()
    assert first.sum() == byround.ngroups
    scopes = dict(all=r >= 0, first=first, fixed10=x == 10, prefix30=x <= 30, fixed45=x == 45, fixed75=x == 75)

    def report(task, scope, mode, forecast, target, pairs):
        mask = scopes[scope]
        group = frame.iloc[mask]
        w = weights(group) if mode == "round" else np.full(len(group), 1 / len(group))

        def score(p):
            if task == "nll":
                return -np.log(np.where(target, p, 1 - p).clip(min=1e-10))
            return ((p - target) ** 2).reshape(n, -1).sum(1)

        values = {k: score(forecast[k])[mask] for k in {key for pair in pairs for key in pair}}
        left = np.column_stack([values[a] for a, b in pairs])
        right = np.column_stack([values[b] for a, b in pairs])
        delta = left - right
        stats = intervals(group, w, delta)
        stats.update(base=w @ left, score=w @ right, gain=w @ delta)
        if scope == "all" and mode == "round":
            event = intervals(group.assign(series=group.event), w, delta)
            stats.update(event_low=event["series_low"], event_high=event["series_high"])
        for j, (ref, key) in enumerate(pairs):
            measures = {}
            if target.ndim == 1:
                measures.update(predicted=w @ forecast[key][mask], observed=w @ target[mask])
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    weighting=mode,
                    task=task,
                    ref=ref,
                    model=key,
                    n=len(group),
                    **measures,
                    **{k: v[j] for k, v in stats.items()},
                )
            )

    counts = [("natural", "round"), ("neural", "round"), ("neural", "adjusted"), ("round", "adjusted")]
    resolution = [
        ("natural", "round"),
        ("passage", "round"),
        ("natural", "gun"),
        ("natural", "flow"),
        ("round", "adjusted"),
        ("no_loss", "round"),
        ("swap", "round"),
        ("passage", "graft"),
        ("round", "graft"),
        ("reverse_graft", "graft"),
    ]
    checks = [("weighted_direction", key) for key in win if key != "weighted_direction"]
    checks.extend([("natural", key) for key in ("round", "gun", "flow", "price", "late")])
    checks.extend([(key, "round") for key in ("weighted_state", "no_loss", "swap", "separate", "uniform_gun")])
    checks.extend(
        [
            (key, "close_ramp")
            for key in (
                "both200",
                "weighted",
                "clock_ramp",
                "close",
                "close_flow",
                "close_natural",
                "close_reverse",
                "close_adjusted",
                "close_no_loss",
                "close_swap",
                "weighted_passage",
                "weighted_state",
                "no_offset",
                "close_gun",
            )
        ]
    )
    checks.extend(
        [
            ("uniform_gun", "adjusted"),
            ("natural_neural", "adjusted"),
            ("neural", "adjusted"),
            ("round", "graft"),
            ("close_ramp", "close_graft"),
            ("joined", "adjusted"),
            ("weighted_passage", "chain_adjusted"),
            ("both200", "round"),
        ]
    )
    compact = [
        ("weighted_direction", name)
        for name in (
            "both200",
            "no_offset",
            "close_ramp",
            "clock_ramp",
            "close",
            "close_cubic",
            "delayed",
            "no_offset_close",
            "blend_round",
            "chain_round",
            "chain_adjusted",
            "round",
        )
    ]
    compact.extend(
        [
            ("natural", "round"),
            ("round", "graft"),
            ("weighted_direction", "close_graft"),
            ("natural_neural", "adjusted"),
            ("state", "weighted_state"),
            ("passage", "weighted_passage"),
            ("clock_ramp", "close_ramp"),
            ("close_swap", "close_ramp"),
        ]
    )
    for scope in scopes:
        for mode in ["round", "clock"] if scope == "all" else ["round"]:
            report("win", scope, mode, win, y, checks if scope == "all" and mode == "round" else compact)
            report("casualty", scope, mode, sets, truth, counts)
            report("resolution", scope, mode, late, obs, resolution)
    report("nll", "all", "round", win, y, compact)
    for key, cols in dict(plant=[1], end=[2, 3], terminal_ct=[2], terminal_t=[3]).items():
        report(key, "all", "round", {k: p[:, cols].sum(1) for k, p in late.items()}, obs[:, cols].sum(1), resolution)
    for key, cols in dict(any_gun=[1, 2, 3, 4, 5], two=[3, 4, 5], exchange=[4]).items():
        report(key, "all", "round", {k: p[:, cols].sum(1) for k, p in sets.items()}, truth[:, cols].sum(1), counts)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    d = development()[0]
    z = inputs()
    if args.split:
        build(z, d, args.split)
        return
    if not args.score:
        for s in SPLITS:
            build(z, d, s)
    report = pd.DataFrame([row for s in SPLITS for row in metrics(d, z, s)])
    report.to_csv(OUT / "keelearly.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
