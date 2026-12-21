"""Kauri. Tracking an attacker after a fresh gun injury.

Primary fixed before scoring. Use Refugegrid development injuries at
ticks with a unique damaging attacker and no opposing firearm damage to
this victim for the preceding second. Require the two actors alive with
known poses at injury tick, +8 and +16 and the round still preplant at
+16. Score each episode equally. Answer asks whether this victim's next
opposing gun damage exchange in the 64 ticks after +16 is a hit on that
attacker. Another exchange involving the victim on the same or earlier
tick defeats the label. Keep early round ends and later plants. Repeat
is the reverse hit. Shoot counts any victim discharge in the same window.
Win is the victim side's round result. Injuries in a round can overlap.

Strict Base controls current alignment both ways, sampled static wall
rays, smoke proxy, flash reports, movement, readiness proxies, health,
team support, and firing and injury history through +16. Turn adds
change in victim alignment over +8..+16 with both positions held at
+16, and estimates peak and final alignment if the same yaw/pitch
increment continues up to eight ticks. Reverse negates the increment.
Stale substitutes -16..-8 and Early 0..8. Wrong changes the endpoint
to a different living enemy if available. World varies position and
duck at fixed heading. Joint also rotates. Strong includes earlier aim
and World, and Rich adds Turn. No inferred sight, attention or intent.

In audit rows acquired means victim error above ten degrees at impact
and at most ten at +16. Compare changing only orientation or only both
positions and stance including eye height from impact to +16. Either or
neither can suffice. Signed rotation/translation instead decompose the
last eight ticks, translating at the old orientation then rotating.
Pointed counts post-cut first discharges by +64 within ten degrees of
the attacker torso frozen at cutoff. Resolved counts anonymous matched
event headings, used only for retrospective audit. Quiet requires no
victim discharge or opposing gun damage exchange involving the victim
during injury +1..16.

Exploratory firing cadence. Use the last three distinct discharge ticks
per combatant during the last second including +16. Active requires both
most recent intervals 3..16 ticks with elapsed time below the interval.
Race compared to Pace adds who is due first, time advantage and the next
two ticks. Lastgap uses the prior interval where available. Facing uses
both errors below ten degrees. Contrast measures victim due first minus
attacker due first, descriptive and confounded. Spacing uses active
intervals per individual, retaining later interruptions.

Order scores four states for the next eight ticks, victim first, attacker
first, tie, neither. Independent actor clocks have eight exact firing
bins and a later/no-shot bin. Estimate empirical frequencies from outer
training only by role and elapsed ticks capped at nine, with .25 per bin.
Period adds latest interval (zero bucket outside 3..16 ticks), Previous
substitutes the older interval. Sequence uses both with 20 observations
of smoothing toward the parent at each step. For the nested Answer/Win
fits, add clock predictions to Pace. Exclude the row's entire series
from its training features, including smoothing counts at every level.
No later firing, missing event flags or realized order in these inputs.

Logistic fits are fold-standardized with C=.1. Strict excludes both teams,
event and map. Teams allows map overlap. Core and extra are sections of
the same held predictions. Positive gains lower Brier. Order uses the
sum over four states with calibration on victim first. Pointwise series
intervals hold forecasts fixed and exclude refit/selection uncertainty.
Alerts take one actor per round at the first answer forecast >=.40.
The local archive indexes development rounds by r and absolute +16 tick.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from jarrahcue16 import fits
from startcover16 import clouds, obscured
from teakcue16 import stats

MEASURE = 16


def load():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "refugegrid-local.npz") as f:
        offsets = f["off"]
        pick = np.where(offsets == MEASURE)[0][0]
        np.testing.assert_array_equal(offsets[: pick + 1], [-64, -32, -16, -8, -1, 0, 8, 16])
        x = f["x"][:, : pick + 1]
        a = f["i"]
        v = f["j"]
        ii = np.arange(len(a))
        valid = ((x[ii, -3:, a, 5] > 0) & (x[ii, -3:, v, 5] > 0)).all(1)
        valid &= (f["plant"] > f["tick"] + MEASURE) & (f["remaining"] >= MEASURE)
        z = {k: f[k][valid] for k in ("r", "tick", "i", "j", "start", "dmg", "remaining")}
        z["x"] = x[valid]
        with np.load(OUT / "refugeline-local.npz") as g:
            for k in ("r", "tick", "off"):
                np.testing.assert_array_equal(f[k], g[k])
            for k in ("forward", "back"):
                z[k] = g[k][valid, : pick + 1] / 4
    r = z["r"]
    m = len(r)
    assert not z["x"][:, -1, :, 13].any()
    frame = d.iloc[r].reset_index(drop=True)
    z.update(frame=frame, k=np.arange(m), flags={})
    z["win"] = frame.win.to_numpy().astype(bool) == (z["j"] < 5)
    for key, source, exclude in (("strict", "both", True), ("teams", "both", False)):
        tr, te = zip(*partners(d, r, n, source, exclude), strict=True)
        z["flags"][key] = (np.stack(tr), np.stack(te))
        assert (np.stack(te).sum(0) == 1).all()
    z["core"] = r < n
    return z


def events(z):
    """History and targets are separate. Any other contact wins a tie."""
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    log = raw[(raw[:, 4] == 1) & (raw[:, 5] <= 2)]
    size = len(z["r"])
    past = np.zeros((size, 10), int)
    first = np.full((size, 4), 999, int)
    shot = np.full(size, 999, int)
    pre = np.full(size, 999, int)
    death = shot.copy()
    ages = np.full((size, 2, 3), 999, int)
    shots = np.full((size, 2), 999, int)
    lo, hi = np.searchsorted(log[:, 0], [z["r"], z["r"] + 1])
    for h, (a, v, when, l, b) in enumerate(zip(z["i"], z["j"], z["tick"], lo, hi, strict=True)):
        _, clock, src, dst, _, kind, dmg = log[l:b].T
        dt = clock - when
        hit = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 0) & (dmg > 0)
        fire = (kind == 2) & (src >= 0)
        loss = (kind == 1) & (dst == v)
        before = (dt >= -16) & (dt <= 0)
        middle = (dt > 0) & (dt <= MEASURE)
        post = (dt > MEASURE) & (dt <= MEASURE + 64)
        assert (hit & (src == a) & (dst == v) & (dt == 0)).any()
        me = fire & (src == v)
        them = fire & (src == a)
        for j, person in enumerate((me, them)):
            elapsed = np.unique(MEASURE - dt[person & (dt <= MEASURE) & (dt > MEASURE - 64)])[:3]
            ages[h, j, : len(elapsed)] = elapsed
            shots[h, j] = dt[person & post].min(initial=999 + MEASURE) - MEASURE
        next_shot = me & post
        shot[h] = dt[next_shot].min(initial=999 + MEASURE) - MEASURE
        pre[h] = dt[me & middle].min(initial=999)
        death[h] = dt[loss & post].min(initial=999 + MEASURE) - MEASURE
        for k, touch in enumerate(
            ((src == v) & (dst == a), (src == a) & (dst == v), (src == v) & (dst != a), (dst == v) & (src != a))
        ):
            first[h, k] = dt[hit & touch & post].min(initial=999 + MEASURE) - MEASURE
            past[h, k] = (hit & touch & middle).sum()
        past[h, 4:] = [
            (me & before).sum(),
            (them & before).sum(),
            (me & middle).sum(),
            (them & middle).sum(),
            (me & middle & (dt > 8)).sum(),
            (them & middle & (dt > 8)).sum(),
        ]
    when = first.min(1)
    assert ((when == 999) | (when + MEASURE <= z["remaining"])).all()
    np.testing.assert_array_equal(pre <= 16, past[:, 6] > 0)
    unique = ((first == when[:, None]).sum(1) == 1) & (when <= 64)
    category = np.where(unique, first.argmin(1), np.where(when <= 64, 4, 5))
    np.testing.assert_array_equal(shot, shots[:, 0])
    z.update(ages=ages, shots=shots, past=past, lead=when, category=category, shot=shot, pre=pre, death=death)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def axis(p):
    yaw, pitch = np.deg2rad(p[:, 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def eye(p):
    q = p[:, :3].copy()
    q[:, 2] += 64 - 18 * p[:, 11]
    return q


def torso(p):
    q = p[:, :3].copy()
    q[:, 2] += 45 - 14 * p[:, 11]
    return q


def angle(p, q):
    vec = torso(q) - eye(p)
    return np.rad2deg(np.arccos(((axis(p) * vec).sum(1) / norm(vec).clip(1)).clip(-1, 1)))


def compose(p, heading):
    v = p.copy()
    v[:, 3:5] = heading[:, 3:5]
    return v


def baseline(z):
    ii = z["k"]
    x = z["x"][:, -1].astype(float)
    a, v = z["i"], z["j"]
    victim = z["x"][ii, :, v].astype(float)
    attacker = z["x"][ii, :, a].astype(float)
    person = victim[:, -1]
    enemy = attacker[:, -1]
    distance = norm(person[:, :3] - enemy[:, :3])
    frame = z["frame"].copy()
    frame["seconds"] = (z["tick"] + MEASURE - z["start"]) / 64
    smoke = clouds(frame)
    theta = degrees(x)
    slots = np.arange(10)
    alive = x[:, :, 5] > 0
    own = slots // 5 == v[:, None] // 5
    different = alive & ~own & (slots != a[:, None])
    alt = np.where(different, theta[ii, v], np.inf).argmin(1)
    alt = np.where(different.any(1), alt, a)
    z.update(
        alt=alt, theta=theta[ii, v, a], opponent=theta[ii, a, v], start_theta=angle(victim[:, -3], attacker[:, -3])
    )
    blocks = [
        np.c_[
            v < 5,
            frame.seconds.to_numpy(),
            z["dmg"],
            distance,
            np.exp(-distance / 600),
            abs(person[:, 2] - enemy[:, 2]),
            z["past"],
            alt != a,
        ]
    ]
    for p, q, history, slot, other, side, wall in (
        (person, enemy, victim, v, a, own, "back"),
        (enemy, person, attacker, a, v, ~own, "forward"),
    ):
        mask = alive & side
        help_ = mask & (slots != slot[:, None])
        before = history[:, -2]
        movement = p[:, :3] - before[:, :3]
        approach = (movement * (q[:, :3] - p[:, :3])).sum(1) / distance.clip(1)
        err = theta[ii, slot, other]
        cover = z[wall][:, -1]
        veil = obscured(smoke, ii, eye(p), torso(q))
        if wall == "back":
            z["smoke"] = veil
        active = (cover > 0) & ~veil
        aligned = np.exp(-err / 5)
        blocks.append(
            np.c_[
                mask.sum(1),
                (mask * x[:, :, 5]).sum(1),
                (mask * x[:, :, 7]).sum(1),
                p[:, 5:8],
                p[:, 8] <= 0,
                p[:, 9:12],
                p[:, 14] > 0,
                norm(movement),
                approach,
                cover,
                veil,
                active,
                aligned,
                np.exp(-err / 20),
                np.exp(-err / 1.5),
                active * aligned,
                (help_ * np.exp(-theta[ii, :, other] / 10)).max(1),
                (help_ * np.exp(-norm(x[:, :, :3] - q[:, None, :3]) / 800)).max(1),
            ]
        )
    return np.concatenate(blocks, 1)


def delta(new, old):
    return (new[:, 3:5] - old[:, 3:5] + 180) % 360 - 180


def changes(z, raw):
    row = z["k"]
    v = z["x"][row, :, z["j"]].astype(float)
    a = z["x"][row, :, z["i"]].astype(float)
    p, q = v[:, -1], a[:, -1]
    old, target = v[:, -2], a[:, -2]
    age0, aim0 = v[:, -3], a[:, -3]
    yaw = delta(p, old)
    valid = (v[:, 2, 5] > 0) & (v[:, 3, 5] > 0)
    stale = delta(v[:, 3], v[:, 2]) * valid[:, None]
    rival = z["x"][row, -1, z["alt"]].astype(float)
    velocity = p[:, :3] - old[:, :3]
    velocity_q = q[:, :3] - target[:, :3]

    def score(step, direction, moving=False):
        current = angle(p, direction)
        readings = []
        for h in (-1, 0.25, 0.5, 0.75, 1):
            loc = p.copy()
            dest = direction.copy()
            loc[:, 3:5] += step * h
            loc[:, 4] = loc[:, 4].clip(-89, 89)
            if moving:
                loc[:, :3] += h * velocity
                dest[:, :3] += h * velocity_q
                loc[:, 11] = (p[:, 11] + h * (p[:, 11] - old[:, 11])).clip(0, 1)
                dest[:, 11] = (q[:, 11] + h * (q[:, 11] - target[:, 11])).clip(0, 1)
            readings.append(angle(loc, dest))
        before = readings[0]
        best = np.minimum.reduce(readings[1:])
        end = readings[-1]
        return np.c_[
            (before - current).clip(-45, 45),
            np.exp(-current / 10) - np.exp(-before / 10),
            np.exp(-end / 5),
            np.exp(-best / 5),
            np.exp(-best / 20),
        ]

    rotation = score(yaw, q)
    reverse = score(-yaw, q)
    world = score(np.zeros_like(yaw), q, True)
    combined = score(yaw, q, True)
    late = angle(p, q)
    initial = angle(age0, aim0)
    after = angle(compose(age0, p), aim0)
    shift = angle(compose(p, age0), q)
    prior = angle(old, target)
    frozen = angle(compose(p, old), q)
    assert np.allclose(late, z["theta"], atol=0.0001)
    # Holding old orientation through translation, then rotating at
    # today's positions, adds exactly to the observed error change.
    turn = frozen - late
    move = prior - frozen
    np.testing.assert_allclose(turn + move, prior - late, atol=1e-6)
    z.update(turn=turn, move=move, prior=prior, frozen=after, shift=shift)
    history = np.c_[np.exp(-initial / 5), np.exp(-initial / 20), np.exp(-prior / 5), np.exp(-prior / 20)]
    state = np.c_[raw, history, world]
    return dict(
        base=raw,
        turn=np.c_[raw, rotation],
        reverse=np.c_[raw, reverse],
        world=np.c_[raw, world],
        joint=np.c_[raw, combined],
        stale=np.c_[raw, score(stale, q)],
        wrong=np.c_[raw, score(yaw, rival)],
        early=np.c_[raw, score(delta(old, age0), q)],
        strong=state,
        rich=np.c_[state, rotation],
    )


def labels(z):
    return dict(answer=z["category"] == 0, repeat=z["category"] == 1, win=z["win"], shoot=z["shot"] <= 64)


def masks(z):
    away = z["start_theta"] > 10
    now = z["theta"] <= 10
    turn = z["frozen"] <= 10
    shift = z["shift"] <= 10
    acquired = away & now
    clean = z["past"][:, :4].sum(1) == 0
    silent = z["past"][:, 6] == 0
    clear = (z["back"][:, -1] > 0) & ~z["smoke"]
    return dict(
        all=np.ones(len(now), bool),
        core=z["core"],
        extra=~z["core"],
        away=away,
        held=~away & now,
        lost=~away & ~now,
        acquired=acquired,
        still_away=away & ~now,
        turn_only=acquired & turn & ~shift,
        shift_only=acquired & ~turn & shift,
        both=acquired & turn & shift,
        neither=acquired & ~turn & ~shift,
        unexchanged=clean,
        silent=silent,
        quiet=silent & clean,
        away_quiet=away & silent & clean,
        new_quiet=acquired & silent & clean,
        other=z["alt"] != z["i"],
        open=clear,
        smoke=z["smoke"],
        no_line=~clear,
    )


def prepare():
    z = load()
    events(z)
    x = changes(z, baseline(z))
    return z, x, labels(z), masks(z)


def cadence(z, x):
    """An exploratory two-clock race, using only emissions by the cutoff."""
    times = z["ages"]
    ago = times[:, :, 0]
    period = times[:, :, 1] - ago
    earlier = times[:, :, 2] - times[:, :, 1]
    previous = (earlier >= 3) & (earlier <= 16)
    live = (period >= 3) & (period <= 16) & (ago < period)
    eta = np.where(live, period - ago, 99)
    both = live.all(1)
    if not np.all((eta > 0) & (eta <= 99)):
        raise ValueError("bad wait")
    face = (z["theta"] < 10) & (z["opponent"] < 10)
    control = np.c_[
        np.exp(-ago / 5), ago.clip(0, 16), live, period.clip(0, 16), previous, earlier.clip(0, 16), both, both & face
    ]
    a = np.c_[x["base"], control]

    def add(time):
        diff = (time[:, 1] - time[:, 0]).clip(-6, 6) * both
        fast = (time <= 2) & live
        first = np.sign(diff)
        return np.c_[diff, first, first * face, fast, fast * face[:, None]]

    def reverse():
        return np.where(live, 1 + ago, 99)

    def lag():
        return np.where(live & previous, (earlier - ago).clip(1, 16), eta)

    z.update(
        active=both, wait=eta, face=face, period=period, stable=previous.all(1) & (abs(period - earlier) <= 1).all(1)
    )
    x.update(
        pace=a,
        race=np.c_[a, add(eta)],
        inverse=np.c_[a, add(reverse())],
        lastgap=np.c_[a, add(lag())],
        tracking=np.c_[a, add(eta), x["turn"][:, x["base"].shape[1] :]],
    )


def order(z):
    """Four categories by tick eight. Keep all ties and silences."""
    left, right = z["shots"].clip(1, 9).T
    return np.select([left < right, right < left, left == 9], [0, 1, 3], default=2)


def laws(z, x, y):
    """Train-only empirical interval trees, excluding each training row's series."""
    from irokocue16 import logistic
    from scipy.special import expit

    n = len(z["r"])
    sr = pd.factorize(z["frame"].series)[0]
    group = np.repeat(sr, 2)
    target = z["shots"].ravel().clip(1, 9) - 1
    ago = z["ages"][:, :, 0].ravel()
    role = np.tile(np.arange(2), n)
    p = z["period"].ravel()
    b = (z["ages"][:, :, 2] - z["ages"][:, :, 1]).ravel()
    p = np.where((p >= 3) & (p <= 16), p, 0)
    b = np.where((b >= 3) & (b <= 16), b, 0)
    ident = role * 10 + ago.clip(max=9)
    nodes = dict(age=ident, period=17 * ident + p, previous=17 * ident + b, sequence=(17 * ident + p) * 17 + b)

    def encode(keys):
        code, distinct = pd.factorize(keys)
        return (code, code * 9 + target, len(distinct) * 9)

    lookup = {key: (encode(v), encode(v * 10000 + group)) for key, v in nodes.items()}
    pred = {k: np.zeros((n, 4)) for k in nodes}
    prob = {k: {name: np.zeros(n) for name in nodes} for k in ("answer", "win")}
    for train, test in zip(*z["flags"]["strict"], strict=True):
        assert not np.intersect1d(sr[train], sr[test]).size
        take = np.repeat(train, 2)

        def histogram(meta, take=take):
            index, values, length = meta
            return np.bincount(values[take], minlength=length).reshape(-1, 9)[index]

        distribution = {}
        for key, (node, series) in lookup.items():
            count = histogram(node) - histogram(series)
            if key == "age":
                law = count + 0.25
            else:
                parent = "period" if key == "sequence" else "age"
                law = count + 20 * distribution[parent]
            law = law / law.sum(1, keepdims=True)
            distribution[key] = law
            u, v = law.reshape(n, 2, 9).transpose(1, 0, 2)
            fast = (u * (1 - v.cumsum(1))).sum(1)
            slow = (v * (1 - u.cumsum(1))).sum(1)
            tie = (u[:, :8] * v[:, :8]).sum(1)
            mass = np.c_[fast, slow, tie, u[:, -1] * v[:, -1]]
            np.testing.assert_allclose(mass.sum(1), 1)
            pred[key][test] = mass[test]
            if key == "previous":
                continue
            design = np.c_[x["pace"], fast, slow, tie, (fast - slow) * z["face"]]
            mu = design[train].mean(0)
            std = design[train].std(0)
            features = np.c_[np.ones(n), (design - mu) / np.where(std < 1e-8, 1, std)]
            for label in prob:
                coef = logistic(features[train], y[label][train])
                prob[label][key][test] = expit(features[test] @ coef)
    for label in prob:
        del prob[label]["previous"]
    for v in pred.values():
        np.testing.assert_allclose(v.sum(1), 1)
    return pred, prob


def audit(z, masks_, rows):
    """Anonymous first shot headings for descriptive outcomes only."""
    from jarrahcue16 import FILE
    from jarrahcue16 import angle as facing

    with np.load(FILE) as f:
        assert len(f.files) == 83
        shots = np.vstack([f[str(k)] for k in range(len(f.files))])
    source = pd.MultiIndex.from_arrays(shots[:, :3].astype(int).T)
    tick = z["tick"] + MEASURE + z["shot"]
    index = pd.MultiIndex.from_arrays([z["r"], tick, z["j"]])
    ref = source.get_indexer(index)
    known = (ref >= 0) & (z["shot"] <= 64)
    np.testing.assert_array_equal(shots[ref[known], 1], tick[known])
    shot = shots[ref, 3:].copy()
    shot[~known] = np.nan
    a = z["x"][z["k"], -1, z["i"]][:, [0, 1, 2, 3, 4, 11]]
    error = facing(shot, a)
    z["error"] = error
    cut = z["category"]
    for scope, m in masks_.items():
        n = m.sum()
        if not n:
            continue
        f = z["frame"].iloc[m]
        reply = m & (cut == 0)
        ci = stats(f, reply[m].astype(float))
        rows.append(
            dict(
                task="audit",
                scope=scope,
                n=n,
                series=f.series.nunique(),
                rounds=f.drop_duplicates(["series", "demo", "round"]).shape[0],
                hits=reply.sum(),
                rate=reply.sum() / n,
                repeats=(cut[m] == 1).sum(),
                other_out=(cut[m] == 2).sum(),
                other_in=(cut[m] == 3).sum(),
                tied=(cut[m] == 4).sum(),
                absent=(cut[m] == 5).sum(),
                round_wins=z["win"][m].sum(),
                win_rate=z["win"][m].mean(),
                fired=(z["shot"][m] <= 64).sum(),
                resolved=known[m].sum(),
                pointed=(error[m] <= 10).sum(),
                death=(z["death"][m] <= 64).sum(),
                median_lead=np.median(z["lead"][reply]) / 64 if reply.any() else np.nan,
                prior=np.median(z["start_theta"][m]),
                now=np.median(z["theta"][m]),
                rotation=np.mean(z["turn"][m]),
                translation=np.mean(z["move"][m]),
                rate_low=ci.get("series_low"),
                rate_high=ci.get("series_high"),
            )
        )
    for role in (0, 1):
        ago = z["ages"][:, role, 0]
        p = z["period"][:, role]
        old = z["ages"][:, role, 2] - z["ages"][:, role, 1]
        actual = ago + z["shots"][:, role]
        for first, last in ((4, 5), (5, 4), (6, 7), (7, 6), (6, 6), (5, 6), (6, 5)):
            m = (old == first) & (p == last) & (ago < p)
            if not m.any():
                continue
            rows.append(
                dict(
                    task="spacing",
                    scope=("victim", "attacker")[role],
                    previous=first,
                    interval=last,
                    n=m.sum(),
                    matches_earlier=(actual[m] == first).sum(),
                    matches_latest=(actual[m] == last).sum(),
                    next_6=(actual[m] == 6).sum(),
                    next_7=(actual[m] == 7).sum(),
                    next_8=(actual[m] == 8).sum(),
                )
            )


def metrics(z, s, key, y, bank, rows, masks_, pairs):
    for scope, mask in masks_.items():
        f = z["frame"].iloc[mask]
        truth = y[mask]
        for old, new in pairs:
            a = bank[old][mask]
            b = bank[new][mask]

            def mse(v, truth=truth):
                return ((v - truth) ** 2).sum(1) if v.ndim == 2 else (v - truth) ** 2

            def measures(v, truth=truth):
                c = v if v.ndim == 2 else np.c_[1 - v, v]
                t = truth if v.ndim == 2 else np.c_[1 - truth, truth]
                likelihood = -np.log((c * t).sum(1).clip(1e-12)).mean()
                accuracy = (t.argmax(1) == c.argmax(1)).mean()
                prob = c[:, 0] if v.ndim == 2 else v
                event = t[:, 0] if v.ndim == 2 else truth
                ece = abs(np.bincount((prob * 10).astype(int).clip(0, 9), prob - event)).sum() / len(event)
                return likelihood, accuracy, ece, prob.mean(), event.mean()

            ref, score = mse(a), mse(b)
            n0, a0, e0, _, _ = measures(a)
            n1, a1, e1, p, ybar = measures(b)
            rows.append(
                dict(
                    task=key,
                    split=s,
                    scope=scope,
                    ref=old,
                    model=new,
                    n=len(f),
                    series=f.series.nunique(),
                    rate=ybar,
                    forecast=p,
                    base=ref.mean(),
                    score=score.mean(),
                    gain=(ref - score).mean(),
                    ref_nll=n0,
                    nll=n1,
                    ref_acc=a0,
                    accuracy=a1,
                    ref_ece=e0,
                    ece=e1,
                    **stats(f, ref - score),
                )
            )


def race(z, pred, rows):
    speed = z["wait"][:, 1] - z["wait"][:, 0]
    valid = z["active"] & (speed != 0)
    shot = np.sign(z["shots"][:, 1] - z["shots"][:, 0])
    ans = z["category"] == 0
    a = pred["sequence"]
    d = a[:, 0] - a[:, 1]
    for scope, mask, sign in (
        ("cycle", valid, speed),
        ("facing", valid & z["face"], speed),
        ("stable", valid & z["stable"], speed),
        ("high", abs(d) >= 0.5, d),
    ):
        left = mask & (sign > 0)
        right = mask & (sign < 0)
        for name, m in (("victim", left), ("attacker", right)):
            rows.append(
                dict(
                    task="race",
                    scope=scope,
                    model=name,
                    n=m.sum(),
                    series=z["frame"].series[m].nunique(),
                    hits=ans[m].sum(),
                    rate=ans[m].mean(),
                    win_rate=z["win"][m].mean(),
                    fires_first=(shot[m] > 0).sum(),
                    attacker_first=(shot[m] < 0).sum(),
                    tie_or_none=(shot[m] == 0).sum(),
                    repeats=(z["category"][m] == 1).sum(),
                    median_lead=np.median(z["lead"][m & ans]) / 64,
                )
            )
        for key, y in (("answer", ans), ("win", z["win"])):
            idx, names = pd.factorize(z["frame"].series)
            draws = np.random.default_rng(16).multinomial(len(names), np.full(len(names), 1 / len(names)), size=10000)

            def rate(m, idx=idx, y=y, draws=draws):
                return (draws @ np.bincount(idx, m * y)) / (draws @ np.bincount(idx, m))

            gap = rate(left) - rate(right)
            low, high = np.nanquantile(gap, [0.025, 0.975])
            rows.append(
                dict(
                    task="contrast",
                    scope=scope,
                    model=key,
                    n=mask.sum(),
                    gain=y[left].mean() - y[right].mean(),
                    series_low=low,
                    series_high=high,
                )
            )


def calls(z, bank, rows):
    for name in ("base", "turn", "pace", "sequence"):
        v = bank[name]
        ok = np.flatnonzero(v >= 0.4)
        ix = ok[np.lexsort((z["j"][ok], -v[ok], z["tick"][ok], z["r"][ok]))]
        choice = ix[np.unique(z["r"][ix], return_index=True)[1]]
        correct = z["category"][choice] == 0
        lead = z["lead"][choice][correct]
        rows.append(
            dict(
                task="alerts",
                scope="first40",
                model=name,
                n=len(choice),
                hits=correct.sum(),
                rate=correct.mean(),
                forecast=v[choice].mean(),
                median_lead=np.median(lead) / 64,
                quarter=(lead >= 16).sum(),
                half=(lead >= 32).sum(),
            )
        )


def main():
    z, x, y, m = prepare()
    cadence(z, x)
    pred, prob = laws(z, x, y)
    rows = []
    audit(z, m, rows)
    race(z, pred, rows)
    slopes = [("age", "period"), ("period", "sequence"), ("previous", "sequence"), ("age", "sequence")]
    common = {key: m[key] for key in ("all", "core", "extra")}
    metrics(z, "strict", "order", np.eye(4)[order(z)], pred, rows, common, slopes)
    save = dict(r=z["r"], tick=z["tick"] + MEASURE, victim=z["j"], attacker=z["i"], order=pred["sequence"])
    for panel, key in (
        ("strict", "answer"),
        ("strict", "repeat"),
        ("strict", "win"),
        ("strict", "shoot"),
        ("teams", "answer"),
    ):
        choices = ["base", "turn", "world", "pace", "race", "lastgap"]
        if panel == "strict" and key == "answer":
            choices = list(x)
        test, bank = fits(z, panel, {k: x[k] for k in choices}, y[key])
        assert test.all()
        pairs = [("base", "turn"), ("world", "turn"), ("base", "pace"), ("pace", "race"), ("race", "lastgap")]
        if panel == "strict" and key == "answer":
            pairs.extend(
                [
                    ("stale", "turn"),
                    ("reverse", "turn"),
                    ("wrong", "turn"),
                    ("early", "turn"),
                    ("turn", "joint"),
                    ("strong", "rich"),
                    ("inverse", "race"),
                    ("race", "tracking"),
                ]
            )
        if panel == "strict" and key in prob:
            bank.update(prob[key])
            pairs.extend(
                [
                    ("base", "sequence"),
                    ("age", "period"),
                    ("period", "sequence"),
                    ("pace", "sequence"),
                    ("age", "sequence"),
                    ("lastgap", "sequence"),
                ]
            )
            for name in ("base", "turn", "pace", "age", "period", "sequence"):
                save[key + "_" + name] = bank[name]
        metrics(z, panel, key, y[key], bank, rows, {"all": m["all"]}, pairs)
        if panel == "strict" and key == "answer":
            calls(z, bank, rows)
            group = {
                name: m[name]
                for name in (
                    "core",
                    "extra",
                    "away",
                    "quiet",
                    "new_quiet",
                    "held",
                    "acquired",
                    "open",
                    "smoke",
                    "other",
                )
            }
            group["first"] = ~pd.Series(z["r"]).duplicated().to_numpy()
            group["active"] = z["active"]
            metrics(
                z, panel, key, y[key], bank, rows, group, [("base", "turn"), ("pace", "sequence"), ("age", "sequence")]
            )
        print(panel, key, flush=True)
    np.savez(OUT / "kauricue-local.npz", **save)
    df = pd.DataFrame(rows)
    print(
        df.query("scope=='all' and task=='answer' and split=='strict'")[
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    df.to_csv(OUT / "kauricue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
