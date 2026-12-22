"""Xenotime. Which outside threat will a quiet player engage?

Development spectator study. Keep Variscite's 23,430 preplant pairs.
The original hidden actor A has no opposing static body ray and at
least two opponents within 800 units, one of them B. Neither member
of the pair fired, dealt or received opposing HP in the last second.
Use the first orientation per unique pair. The primary outcome is the
first opposing HP involving A or B by +192, after neither has fired or
exchanged opposing HP in +1..63. Count gun damage either way between
one member and a third player. Early, internal, tied, non-gun or missing
first events use null. There are 8 possible outside links in 2 directions.
An outsider may already be active. Score all pairs equally.

Fixed primary before scoring. Strict 17-state summed Brier for Response
versus State at identical event mass. Predict any outside encounter by
three seconds then quiet first second conditional on it, both using
Variscite Rival inputs with the new targets. Conditional on a clean
event in training, fit which link (variable-choice softmax) then which
direction (logistic). Integrate forecasts over all possible links at
the pause. No held event enters a fit. Include Wavellite projected
paths, current and historical aim, recent step and gun access proxies,
distance, yaw-only improvement toward the outside player's position
at -32 and translational bearing change. Response adds interactions
of the orientation change with prior step and gun evidence.

Use the latest recorded step or gun discharge per emitter during ages
32..63. For steps use the recorded radius and source position. For guns
use a 2,000-unit straight-line cutoff and interpolated source. Estimate
listener at message from 8 Hz demo poses. These are emitted cues, not
proof of audibility or intent. No obstruction, masking or voice data.
Some demos have no step channel. The outcome-direction model stays
agnostic to whether a player turned in response to an event.

Other checks exploratory. Prior moves the turn one second earlier,
Concurrent swaps in messages during the turn. Wrong reassigns messages
to another living candidate of the same recipient when possible.
World uses bearing change at fixed yaw. Step and Gun isolate cues,
Bare omits timing and turn additions. Strict excludes teams, event
and map. Transfers overlap. Series intervals resample series with
predictions fixed. Positive gain lowers loss. Clock keeps a single
predefined pair per unique pause. Conditional accuracy is diagnostic.

Descriptive audits use a unique candidate per pause, listener and emitter.
Require both alive throughout, no potential vision at ages 64,32,0 and
an initial absolute bearing error of 15..150 degrees. Compare a possible
single-channel cue with no evidence from the comparison channel. Use
other opponents available to the SAME recipient at that clock, separated
by at least 25 degrees and within 35 degrees of starting absolute error,
preferring closest error, distance and travel. Tight restricts distance,
motion and angle gaps further. Radius instead matches in-range versus
out-of-range step emitters among near-boundary candidates on the same
map and recipient side, comparing distinct series. The radius interval resamples
series on both sides at once, retaining repeated controls. First uses
no recorded step from that source in ages 64..95 regardless of range,
All allows earlier reports on both sides. Radius thresholds are fractions
of the recorded 1100 units, with ±20%, ±10% or ±5% range and placebo
bands centered on 75% and 125%. Age limits are inclusive. Keep
raw counts and series intervals, not causal estimates. All matches may
reuse controls. Early means the pre-cue interval -96..-64, toward the
same frozen bearing as Turn (-32..0). During is -64..-32. World freezes
orientation instead. Acquire means ending within 10 degrees. Matched
weights count emitters equally. Selection on quiet and hidden conditions
through the end, geometry and prior trajectories confound attribution.
Calls name one entire directed link per round at first qualifying alert.
Budget100 sets the threshold retrospectively. Slots are one-based.
"""

import numpy as np
import pandas as pd
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from quincecue16 import odds
from scipy.special import expit
from teakcue16 import stats
from variscitecue16 import data
from wavellitecue16 import axes, choice, participants


def events(d):
    # Timing of shots and outcomes deliberately kept in distinct arrays.
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(d["r"])
    age = np.full((n, 10, 3), 999)
    source_lag = np.full(n, 999)
    kill = np.full(n, 999)
    label = np.full(n, 8)
    outgoing = np.zeros(n, bool)
    for _, index in pd.Series(np.arange(n)).groupby(d["indices"]):
        h = index.to_numpy()
        k = h[0]
        start, stop = np.searchsorted(ev[:, 0], [d["r"][k], d["r"][k] + 1])
        _, t, i, j, gun, kind, hp = ev[start:stop].T
        dt = t - d["tick"][k]
        shot = (i >= 0) & (gun == 1) & (kind == 2)
        hurt = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 0) & (hp > 0)
        recent = shot & (dt <= 0) & (dt > -96)
        days = -dt[recent]
        latest = np.full((10, 3), 999)
        np.minimum.at(latest, (i[recent], days // 32), days)
        age[h] = latest
        for k in h[(d["hp"][h] <= 192) & ~d["any"][h]]:
            a, b = d["a"][k], d["b"][k]
            when = d["hp"][k]
            first = hurt & (dt == when) & ((i == a) | (i == b) | (j == a) | (j == b))
            l = np.flatnonzero(first)[0]
            p, q = i[l], j[l]
            if not ((i[first] == p) & (j[first] == q) & (gun[first] == 1)).all():
                continue
            out = p in (a, b)
            other, partner = (q, p) if out else (p, q)
            assert other not in (a, b)
            edge = np.flatnonzero(d["source"][k] == other)[0]
            assert d["valid"][k, edge] and d["target"][k, edge] == partner
            label[k] = edge
            outgoing[k] = out
            acts = (shot & (i == other)) | (hurt & ((i == other) | (j == other)))
            source_lag[k] = dt[(dt > 0) & acts].min()
            death = (kind == 1) & (gun == 1) & (i == p) & (j == q) & (dt >= when) & (dt <= when + 128)
            kill[k] = dt[death].min(initial=999)
    outside = label != 8
    yes = outside & ~d["early"]
    assert (yes & ~outgoing).sum() == 884
    d.update(intercept=yes, outside=outside, whom=label, give=outgoing, lag=source_lag, convert=kill)
    print("outside", outside.sum(), "clean", yes.sum(), "outgoing", (yes & outgoing).sum(), flush=True)
    return age


def wrap(x):
    return (x + 180) % 360 - 180


def predictor(d, guns):
    k = d["indices"]
    with np.load(OUT / "edgeboard-local.npz") as f:
        absolute = f["r"][k]
        valid = f["valid"][k]
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")[absolute]
    i, j = d["source"], d["target"]
    z = np.arange(len(i))[:, None]
    good = d["valid"]
    np.testing.assert_array_equal(valid[z, i * 5 + j % 5], good)
    with np.load(OUT / "demosound-local.npz") as f:
        reports = f["events"][absolute, -3:, :, 1]
        available = f["available"][absolute]

    def position(w, age):
        t = np.minimum(age, 96)
        frame = 16 - t // 8
        frac = t[:, :, None] % 8 / 8
        return (1 - frac) * fine[z, frame, w, :3] + frac * fine[z, frame - 1, w, :3]

    d.update(old_report=reports[z, 0, i, 0] > 0)

    def emission(window):
        msg = reports[z, 2 - window, i]
        step_age = (msg[:, :, 1] + 32 * window).astype(int)
        source = msg[:, :, 3:6]
        distance = np.linalg.norm(source - position(j, step_age), axis=2)
        if window == 1:
            d.update(step_age=step_age, radius=msg[:, :, 2], reported=(msg[:, :, 0] > 0), distance=distance)
        step = good & (msg[:, :, 0] > 0) & (distance <= msg[:, :, 2]) & (step_age > 0)
        ages = guns[z, i, window]
        dist = np.linalg.norm(position(i, ages) - position(j, ages), axis=2)
        if window == 1:
            d.update(gun_age=ages)
        gun = good & (ages < 999) & (dist <= 2000) & (ages > 0)
        return np.stack([step, gun], 2).astype("f")

    pulse = emission(1)
    concurrent = emission(0)
    old = emission(2)
    wrong = pulse[z, d["peer"]]

    def bearing(back, person=i):
        dx = fine[z, -1 - back, person, :2] - fine[z, -1 - back, j, :2]
        return np.degrees(np.arctan2(dx[..., 1], dx[..., 0]))

    def yaw(back):
        return fine[z, -1 - back, j, 3]

    angle = bearing(4)
    now = bearing(0)
    before = wrap(angle - yaw(4))
    after = wrap(angle - yaw(0))
    end = wrap(now - yaw(4))
    previous = wrap(angle - yaw(12))
    later = wrap(angle - yaw(8))

    def advance(a, b):
        raw = np.abs(a) - np.abs(b)
        return np.stack([raw.clip(-60, 60) / 60, np.exp(-np.abs(b) / 18) - np.exp(-np.abs(a) / 18)], 2)

    update = advance(before, after)
    world = advance(before, end)
    pre = advance(previous, later)
    mate = np.where(j == d["a"][:, None], d["b"][:, None], d["a"][:, None])
    separation = np.abs(wrap(angle - bearing(4, mate)))
    pos = fine[z, -5, i, :3] - fine[z, -5, j, :3]
    gap = np.linalg.norm(pos, axis=2)
    travel = np.linalg.norm(fine[z, -1, i, :2] - fine[z, -5, i, :2], axis=2)
    fixed = np.stack(
        [
            np.abs(before),
            np.abs(wrap(now - yaw(0))),
            np.exp(-np.abs(before) / 20),
            separation,
            gap,
            travel,
            np.abs(wrap(yaw(0) - yaw(4))),
            np.abs(pos[:, :, 2]),
        ],
        2,
    )
    base = axes(d)[0]["paths"]
    state = np.concatenate([base, fixed, update, world, pulse], axis=2)

    def cross(value, sound):
        return (value[:, :, :, None] * sound[:, :, None, :]).reshape(len(i), 8, 4)

    mix = cross(update, pulse)
    extra = dict(
        response=mix,
        prior=cross(pre, pulse),
        world=cross(world, pulse),
        wrong=cross(update, wrong),
        concurrent=cross(update, concurrent),
        step=mix[:, :, ::2],
        gun=mix[:, :, 1::2],
        old=cross(update, old),
    )
    # Store small additions separately to avoid duplicating full templates.
    mask = (fine[z, -13, i, 5] > 0) & (fine[z, -13, j, 5] > 0)
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][absolute, -3:]
    view = np.zeros_like(good)
    for t in range(3):
        view |= seen[z, t, i, j] | seen[z, t, j, i]
    d.update(
        pulse=pulse,
        oldpulse=old,
        newpulse=concurrent,
        available=available,
        view=view,
        prior=previous,
        mid=later,
        before=before,
        after=after,
        gap=gap,
        travel=travel,
        world=end,
        separation=separation,
        known=mask,
        rows=absolute,
    )
    print("messages", pulse.sum((0, 1)), "available", available.sum(), flush=True)
    return base, state, extra


def direction(z, d, train, test):
    row = np.where(train & d["intercept"])[0]
    raw = z[row, d["whom"][row]].astype(float)
    mu = raw.mean(0)
    sd = raw.std(0)
    sd = np.where(sd < 1e-5, 1, sd)
    state = np.c_[np.ones(len(raw)), ((raw - mu) / sd).clip(-6, 6)]
    beta = logistic(state, d["give"][row], penalty=80)
    return expit(beta[0] + ((z[test] - mu) / sd).clip(-6, 6) @ beta[1:])


def estimate(d, m, predictors, split):
    train, test = d["folds"][split]
    held = test.any(0)
    assert held.sum() == test.sum()
    n = len(held)
    prob = np.zeros(n)
    base, state, extra = predictors
    names = ["state", "response", "bare"]
    if split == "strict":
        names.extend(["step", "gun", "world", "prior", "wrong", "concurrent", "old"])
    for a, b in zip(train, test, strict=True):
        if not b.any():
            continue
        assert not (a & b).any()
        prob[b] = odds(m["rival"], a, b, d["outside"]) * odds(m["rival"], a & d["outside"], b, d["intercept"])
    result = {}
    heads = {}
    for name in names:
        if name == "bare":
            z = base
        elif name == "state":
            z = state
        else:
            z = np.concatenate([state, extra[name]], axis=2)
        link = np.zeros((n, 8))
        side = np.zeros_like(link)
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            link[b] = choice(z, d, a, b)
            side[b] = direction(z, d, a, b)
        np.testing.assert_allclose(link.sum(1), held)
        heads[name] = (link, side)
        if name in ("state", "response", "bare"):
            print(split, name, flush=True)
    heads["name"] = (heads["response"][0], heads["state"][1])
    heads["side"] = (heads["state"][0], heads["response"][1])
    for key, (link, side) in heads.items():
        mass = link * prob[:, None]
        value = np.concatenate([mass * (1 - side), mass * side], axis=1)
        assert not value[:, :8][~d["valid"]].any()
        assert np.isfinite(value).all()
        np.testing.assert_allclose(prob, value.sum(1))
        result[key] = value
    return held, result, heads


def score(d, split, held, result, heads, rows):
    yes = d["intercept"]
    y = d["whom"] + 8 * d["give"].astype(int)
    label = np.where(yes, y, 16)
    true = np.eye(17)[label]
    clock = np.zeros(len(held), bool)
    clock[np.unique(d["indices"], return_index=True)[1]] = True

    def measures(key):
        p = result[key]
        link, side = heads[key]
        complete = np.c_[p, 1 - p.sum(1)]
        marked = side[np.arange(len(held)), d["whom"].clip(0, 7)]
        return dict(
            brier=((complete - true) ** 2).sum(1),
            nll=-np.log((complete * true).sum(1).clip(1e-10)),
            wrong=(p.argmax(1) != label).astype(float),
            link=((link - np.eye(9)[d["whom"]][:, :8]) ** 2).sum(1),
            side=(marked - d["give"]) ** 2,
            sign=((marked > 0.5) != d["give"]).astype(float),
        )

    point = {key: measures(key) for key in result}
    comparisons = [(name, "response") for name in result if name != "response"]
    comparisons.append(("bare", "state"))
    for ref, name in comparisons:
        for task, u in point[ref].items():
            if task != "brier" and ref in ("side", "name"):
                continue
            if split != "strict" and task in ("nll", "sign"):
                continue
            b = point[name][task]
            conditional = task not in ("brier", "nll")
            subset = held & yes if conditional else held
            scopes = dict(all=subset)
            if ref == "state" and task == "brier":
                scopes.update(clock=held & clock, recorded=held & d["available"])
            for scope, m in scopes.items():
                change = u[m] - b[m]
                record = dict(
                    split=split,
                    ref=ref,
                    model=name,
                    task=task,
                    scope=scope,
                    n=m.sum(),
                    events=yes[m].sum(),
                    base=u[m].mean(),
                    score=b[m].mean(),
                    gain=change.mean(),
                    old=(result[ref][m].argmax(1) == label[m]).sum(),
                    correct=(result[name][m].argmax(1) == label[m]).sum(),
                    **stats(d["frame"].loc[m], change),
                )
                rows.append(record)
                if (task == "brier" and scope == "all") or (ref == "state" and scope == "all" and split == "strict"):
                    print(
                        "score",
                        split,
                        task,
                        ref,
                        name,
                        record["old"],
                        record["correct"],
                        *[round(record[k], 8) for k in ("base", "score", "gain", "series_low", "series_high")],
                        flush=True,
                    )
    return label


def audit(d, rows):
    # Unique directed links irrespective of how many possible partners
    # share the same listener and emitter.
    use = d["valid"] & d["known"] & ~d["view"] & (np.abs(d["before"]) >= 15) & (np.abs(d["before"]) <= 150)
    a, b = np.where(use)
    key = (d["indices"][a] * 10 + d["target"][a, b]) * 10 + d["source"][a, b]
    ix = np.unique(key, return_index=True)[1]
    a, b = a[ix], b[ix]
    frame = d["frame"].iloc[a].reset_index(drop=True)

    def get(name):
        return d[name][a, b]

    pulse = get("pulse")
    gap = get("gap")
    travel = get("travel")
    angle = get("before")
    absolute = np.abs(angle)
    other = get("oldpulse").any(1)
    same = get("target")
    early = np.abs(get("prior")) - np.abs(get("mid"))
    delta = absolute - np.abs(get("after"))
    timing = np.abs(get("mid")) - absolute
    world = absolute - np.abs(get("world"))
    quantities = dict(
        turn=delta,
        early=early,
        during=timing,
        world=world,
        gain=delta - early,
        acquire=(np.abs(get("after")) <= 10).astype(float),
        sweep=(delta >= 15).astype(float),
        motion=travel,
        distance=gap,
        error=absolute,
    )

    def measure(channel, group, left, right):
        if len(left) < 5:
            return
        f = frame.iloc[left]

        def interval(x, y):
            if not group.startswith("radius"):
                return stats(f, x - y)
            tables = pd.factorize(pd.concat([f.series, frame.iloc[right].series]))
            ids = tables[0]
            m = len(tables[1])
            u, v = np.split(ids, 2)
            rng = np.random.default_rng(7011)
            w = rng.multinomial(m, np.full(m, 1 / m), size=4000)

            def means(q, values):
                den = w @ np.bincount(q, minlength=m)
                num = w @ np.bincount(q, weights=values, minlength=m)
                return np.divide(num, den, out=np.full(len(w), np.nan), where=den > 0)

            low, high = np.nanquantile(means(u, x) - means(v, y), [0.025, 0.975])
            return dict(series_n=m, series_low=low, series_high=high)

        for name, value in quantities.items():
            x = value[left]
            y = value[right]
            rec = dict(
                task="match",
                model=channel,
                scope=group,
                ref=name,
                n=len(left),
                old=len(np.unique(right)),
                clocks=len(np.unique(d["indices"][a[left]])),
                base=y.mean(),
                score=x.mean(),
                gain=(x - y).mean(),
                **interval(x, y),
            )
            rows.append(rec)
            if name in ("turn", "early", "gain", "acquire") and not group.startswith("radius"):
                print(
                    "match",
                    channel,
                    group,
                    name,
                    len(left),
                    *[round(rec.get(q, np.nan), 5) for q in ("base", "score", "gain", "series_low", "series_high")],
                    flush=True,
                )

    gid = d["indices"][a] * 10 + same
    right_pool = np.where(~pulse.any(1) & ~other)[0]
    for t, kind in enumerate(("step", "gun")):
        focal = np.where((pulse[:, t] > 0) & (pulse[:, 1 - t] == 0) & ~other)[0]
        lo, hi = np.searchsorted(gid[right_pool], (gid[focal], gid[focal] + 1))
        index = lo[:, None] + np.arange(5)
        control = right_pool[np.minimum(index, len(right_pool) - 1)]
        da = np.abs(absolute[focal, None] - absolute[control])
        dg = np.abs(gap[focal, None] - gap[control])
        dv = np.abs(travel[focal, None] - travel[control])
        sep = np.abs(wrap(angle[focal, None] - angle[control]))
        loss = da / 20 + dg / 300 + dv / 60
        for case, mask in [("same", (da <= 35) & (dg <= 800)), ("tight", (da <= 20) & (dg <= 400) & (dv <= 60))]:
            ok = mask & (sep >= 25) & (index < hi[:, None])
            row = np.flatnonzero(ok.any(1))
            col = np.argmin(np.where(ok[row], loss[row], np.inf), axis=1)
            ctrl = control[row, col]
            assert np.array_equal(gid[focal[row]], gid[ctrl])
            measure(kind, case, focal[row], ctrl)
    # Radius check. Match across sessions on the same map while
    # restricting to opponents who ALSO emitted a recorded step.
    ratio = get("distance") / get("radius").clip(min=1)
    first = get("reported") & (pulse[:, 1] == 0) & (get("radius") > 0)

    side = same // 5
    arena = frame["map"].to_numpy()
    series = frame.series.to_numpy()
    for label, active in [("first", first & ~get("old_report")), ("all", first)]:
        for center, band in [(1, 0.2), (1, 0.1), (1, 0.05), (0.75, 0.1), (1.25, 0.1)]:
            near = np.flatnonzero(active & (ratio <= center) & (ratio >= center - band))
            far = np.flatnonzero(active & (ratio > center) & (ratio <= center + band))
            left = []
            right = []
            for v in near:
                candidate = far[(arena[far] == arena[v]) & (side[far] == side[v]) & (series[far] != series[v])]
                da = np.abs(absolute[v] - absolute[candidate])
                dv = np.abs(travel[v] - travel[candidate])
                dg = np.abs(gap[v] - gap[candidate])
                ok = (da <= 15) & (dv <= 50) & (dg <= 350)
                if not ok.any():
                    continue
                loss = da / 15 + dv / 50 + dg / 350 + np.abs(early[v] - early[candidate]) / 30
                left.append(v)
                right.append(candidate[np.argmin(np.where(ok, loss, np.inf))])
            measure("step", f"radius_{label}_{center}_{band}", np.array(left), np.array(right))


def alerts(d, split, held, bank, label, rows):
    r = d["r"]
    t = d["tick"]
    yes = d["intercept"]
    for name in ("state", "response", "bare"):
        p = bank[name]
        q = p.max(1)
        pick = p.argmax(1)
        good = pick == label
        idx = np.flatnonzero(held)
        order = idx[np.lexsort((idx, -q[idx], d["indices"][idx]))]
        top = order[np.unique(d["indices"][order], return_index=True)[1]]
        peak = np.zeros(r.max() + 1)
        np.maximum.at(peak, r[top], q[top])
        for typ, threshold in [("budget100", np.sort(peak)[-100]), ("call", 0.10), ("call", 0.15), ("call", 0.20)]:
            use = top[q[top] >= threshold]
            if not len(use):
                continue
            order = use[np.lexsort((t[use], r[use]))]
            ids = order[np.unique(r[order], return_index=True)[1]]
            hits = ids[good[ids]]
            src = pick[hits] % 8
            pair = yes[ids] & (d["whom"][ids] == pick[ids] % 8)
            rows.append(
                dict(
                    split=split,
                    task=typ,
                    model=name,
                    cut=threshold,
                    n=len(ids),
                    events=len(hits),
                    rate=good[ids].mean(),
                    forecast=q[ids].mean(),
                    wrong_direction=pair.sum() - len(hits),
                    early=d["early"][ids].sum(),
                    interrupted=yes[ids].sum(),
                    three_clean=(d["lag"][hits] >= 64).sum(),
                    converted=(d["convert"][hits] < 999).sum(),
                    damage=d["hp"][hits].mean() / 64 if len(hits) else np.nan,
                    action=d["lead"][hits].mean() / 64 if len(hits) else np.nan,
                    step=d["pulse"][hits, src, 0].sum(),
                    gun=d["pulse"][hits, src, 1].sum(),
                )
            )
            if typ == "budget100" and split == "strict":
                print("budget", name, len(hits), q[ids].sum(), pair.sum(), d["early"][ids].sum(), flush=True)
        if split != "strict" or name != "response":
            continue
        ix = pick % 8
        ar = np.arange(len(r))
        turn = np.abs(d["before"][ar, ix]) - np.abs(d["after"][ar, ix])
        for channel, sound in enumerate(("step", "gun")):
            active = (d["pulse"][ar, ix, channel] > 0) & (turn >= 10) & held
            for reason, criterion in [
                ("hit", good),
                ("wrongside", yes & ~good & (d["whom"] == ix)),
                ("early", d["early"]),
            ]:
                use = np.flatnonzero(active & criterion)
                if not len(use):
                    continue
                k = use[np.argmax(q[use])]
                v = ix[k]
                f = d["frame"].iloc[k]
                print(
                    "example",
                    sound,
                    reason,
                    f.demo,
                    f["round"],
                    f.seconds,
                    r[k],
                    t[k],
                    slot(d["a"][k]),
                    slot(d["b"][k]),
                    "listener",
                    slot(d["target"][k, v]),
                    "emitter",
                    slot(d["source"][k, v]),
                    "age",
                    d[sound + "_age"][k, v],
                    "error",
                    d["before"][k, v],
                    d["after"][k, v],
                    "pred",
                    pick[k] >= 8,
                    q[k],
                    "actual",
                    label[k],
                    d["give"][k],
                    d["hp"][k],
                    d["lead"][k],
                    d["lag"][k],
                    d["convert"][k],
                    flush=True,
                )


def main():
    d, m = data()
    participants(d)
    guns = events(d)
    predictors = predictor(d, guns)
    rows = []
    audit(d, rows)
    for split in d["folds"]:
        test, bank, heads = estimate(d, m, predictors, split)
        label = score(d, split, test, bank, heads, rows)
        alerts(d, split, test, bank, label, rows)
    pd.DataFrame(rows).to_csv(OUT / "xenotimecue.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
