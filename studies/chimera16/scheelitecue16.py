"""Scheelite. Will a player fire before a wound breaks a quiet passage?

Development only at Petalite clocks. Both sides have at least two alive,
a living cross-team pair is within 1200 units, the C4 is unplanted, and
nobody discharged a gun or dealt opposing positive HP in ticks -63..0.
Target the first unique firearm discharge, requiring 64..192 ticks of
lead AND no positive enemy damage of any type up to and including that
tick. Early fire, simultaneous openers, immediate hits, other damage
and empty intervals all count as none. Calling this preemptive describes
event timing only. Neither purpose, sound perception, nor aim at a named
player is measured. These are spectator readouts.

Primary set before scoring. Strict all-clock summed 11-state Brier for
the shooter or none, React versus Lanes. Keep occurrence fixed. Lanes
includes actor motion, weapon readiness, aim, current line potential,
projected geometry against every opponent, pressure on teammates and
access to common threats. React adds potential step cues and aim turns.
Earlier step timing, another live listener, fast movement without an
emission requirement, wrong enemy, reversed motion and gun controls
are secondary. No future outcomes select eligibility.

Motion adds extrapolation along the observed 16-tick displacement out
to one second with static wall, smoke and present gaze controls from
Triggerpath. Current omits this projection. Other rotates living foes in
teammates' common lanes, Reverse reverses the projections. Previous uses
the active item a second earlier. Unarmed removes explicit item columns
only, retaining readiness-dependent geometry terms. All controls refit.

React tags opponent step events at ticks -47..-16 in eight-tick bins
from Prehnite. Require estimated range <=1100, omitting bins with nearby
allied steps. Measure horizontal realignment toward the bearing frozen
at -16. Earlier shifts both back 32 ticks. Wrong_ear cycles listeners
among live teammates, preserving the real candidate's personal angle.
Speed uses recent opponent speed >=145 with current range instead. Guns
adds current weapon family, ammunition and item history. Repeat adds
personal discharge counts and recency in lags 64..319. Stale shifts
those lags back 256 ticks. Peer_gun and Peer_fire rotate those terms
among live teammates. The weapon and recurrence studies are exploratory.

First forecasts use held logistic occurrence from aggregate geometry
times conditional choice among all live shooters. Occurrence separately
tries a direct fit versus first predicting a second of quiet and then
the qualifying event. The latter model is trained on surviving quiet
intervals and applied without observing future quiet. Rich adds team
and step context to its second conditional. Exploratory Combined pairs
the two-stage clock with Repeat after the pilot. Proper all-clock scoring
retains all none outcomes. Strict holds out map, event and both teams.
Teams permits common maps, Maps holds out only map. Gains are reference
minus candidate Brier with 10,000 paired series resamples, held forecasts
fixed. Named scores sum over all eleven terms, including no event.
Other comparisons are exploratory and refit panels overlap.

Follow-up labels are joint with the qualifying opening. Own and Ally
require the opener or teammate to cause the unique first opposing gun
injury within two seconds after opening fire. Personal requires the
opener to take that injury. Initiative combines Own and Ally. Convert
also requires the side win. Fatal adds the opener killing that victim
by tick +320 relative to the initial pause. Loss counts opener death
through +320. Counter and Join identify the unique next distinct firing
player, before opposing damage and within one second of the first shot,
on the other side or same side respectively. They need not fire at the
same target. Won forecasts a qualifying opener AND that side winning.

For these secondary labels, train conditional outcomes given each
possible opener, then integrate using the same Lanes forecasts. Named
keeps identity, Integrated sums over it, Actual_actor diagnoses after
the fact by revealing only which candidate opened on qualified clocks.
Observed comparisons use actual outcomes and are descriptive. The first
qualifying forecast per round is scored at each alert level. Lead is
median seconds to the first shot for a correct name. Examples selected
retrospectively. No claims of intervention effects or validation.
"""

import numpy as np
import pandas as pd
from costhurt16 import family
from edgepick16 import fit
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from petalitecue16 import first, plans, sample
from scipy.special import expit, softmax
from tidetail16 import intervals


def events(z):
    ev = np.load(OUT / "popfire-local.npz")["events"]
    active = (ev[:, 2] >= 0) & (ev[:, 3] >= 0) & (ev[:, 2] // 5 != ev[:, 3] // 5) & (ev[:, 5] == 0) & (ev[:, 6] > 0)
    ev = ev[active]
    n = len(z["r"])
    ix = np.arange(n)
    a, b = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    cnt = b - a
    r = np.repeat(ix, cnt)
    k = np.arange(len(r)) + (a + cnt - cnt.cumsum())[r]
    t = ev[k, 1] - z["tick"][r]
    u = (t > 0) & (t <= 320)
    rows = r[u]
    src, dst, gun = ev[k[u], 2:5].T
    lag = t[u]
    hp = np.full(n, 999)
    np.minimum.at(hp, rows, lag)
    hit = np.full((n, 50), 999)
    firearm = gun == 1
    np.minimum.at(hit, (rows[firearm], (5 * src + dst % 5)[firearm]), lag[firearm])
    np.testing.assert_array_equal(np.minimum(hit, 193), z["damage"])
    tick = hit.min(1)
    edge = hit.argmin(1)
    shooter = edge // 5
    victim = edge % 5 + 5 * (shooter < 5)
    f = z["shot"]
    start = f.min(1)
    actor = f.argmin(1)
    quiet = z["lead"] >= 64
    assert np.array_equal(z["lead"], np.minimum(hp, start))
    unique = (f == start[:, None]).sum(1) == 1
    pre = (start <= 192) & unique & (hp > start)
    qualifies = pre & quiet
    assert z["live"][ix[pre], actor[pre]].all()
    # No look-ahead: every variable here, including actual participants,
    # belongs to training labels or evaluation diagnostics.
    wound = qualifies & (tick <= start + 128) & ((hit == tick[:, None]).sum(1) == 1)
    own = wound & (shooter == actor)
    ally = wound & (shooter // 5 == actor // 5) & ~own
    opponent = wound & (shooter // 5 != actor // 5)
    wrong = opponent & (victim == actor)
    fatal = own & (z["kill"][ix, actor, victim] <= 320)
    loss = qualifies & (z["death"][ix, actor] <= 320)
    win = z["frame"].win.to_numpy(bool) == (actor < 5)
    shot = np.where(np.arange(10) == actor[:, None], 999, f)
    second = shot.min(1)
    teammate = shot.argmin(1)
    join = qualifies & (second <= start + 64) & (second < hp) & ((shot == second[:, None]).sum(1) == 1)
    both = join & (teammate // 5 == actor // 5)
    answer = join & ~both
    z.update(
        start=start,
        actor=actor,
        tick2=second,
        joiner=teammate,
        hp=hp,
        hit=tick,
        shooter=shooter,
        victim=victim,
        win=win,
        truth=qualifies[:, None] & (np.arange(10) == actor[:, None]),
    )
    return dict(
        quiet=quiet,
        pre=pre,
        opening=qualifies,
        wound=wound,
        own=own,
        ally=ally,
        opponent=opponent,
        personal=wrong,
        fatal=fatal,
        loss=loss,
        convert=(own | ally) & win,
        won=qualifies & win,
        join=both,
        counter=answer,
        initiative=own | ally,
    )


def pack(*v):
    return np.stack(np.broadcast_arrays(*v), axis=-1).astype("f")


def shift(mask):
    choices = np.arange(mask.shape[1])
    result = np.broadcast_to(choices, mask.shape)
    for offset in range(len(choices) - 1, 0, -1):
        alt = (choices + offset) % len(choices)
        result = np.where(mask[:, alt], alt, result)
    return result


def features(z, f):
    n = len(z["r"])
    ix = np.arange(n)
    pos = z["pos"]
    live = z["live"]
    s = f["state"].reshape(n, 10, 5, -1)
    near, aim, rival, visible, reverse, wall, smoke = [s[..., i] for i in [0, 2, 3, 9, 10, 13, 15]]
    actor = np.arange(10)[:, None]
    other = np.arange(5)[None, :] + 5 * (actor < 5)
    linked = np.minimum(actor, other) * 5 + np.maximum(actor, other) - 5
    peer = 5 * (actor >= 5) + np.arange(5)[None, :]
    mate = live[:, peer] & (peer != actor)
    true_opp = near > 0
    snap = z["snap"]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[z["absolute"]]
    holding = gear[..., 0]

    def max_(a):
        return a.max(2)

    ready = ((holding >= 4) & (gear[..., 1] > 0) & (gear[..., 2] == 0)) & (~max_(s[..., 24].astype(bool)))[:, None]
    np.testing.assert_array_equal(ready[:, -1] & live, max_(s[..., 16]) > 0)

    def displacement(j):
        return ((pos[:, j, :, :2] - pos[:, j - 2, :, :2]) / 62.5).clip(-1, 1)

    speed = np.linalg.norm(displacement(-1), axis=2)
    oldspeed = np.linalg.norm(displacement(-3), axis=2)

    # Actor-specific change of aim to a relative bearing frozen before
    # the turn. A moving enemy alone cannot generate this measurement.
    def rotation(j):
        previous = pos[:, j]
        xy = previous[:, other, :2] - previous[:, actor, :2]
        azimuth = np.rad2deg(np.arctan2(xy[..., 1], xy[..., 0]))

        def err(k):
            return np.abs((azimuth - pos[:, k, :, 3, None] + 180) % 360 - 180)

        start, finish = err(j), err(j + 2)
        return np.exp(-finish / 20) * true_opp, ((start - finish) / 35).clip(-1, 1) * true_opp

    aligned, turn = rotation(-3)
    rotation_abs = np.abs((pos[:, -1, :, 3] - pos[:, -3, :, 3] + 180) % 360 - 180)
    hspeed = np.linalg.norm(displacement(-1), axis=2)
    heading = pos[:, -1, other, :2] - pos[:, -1, actor, :2]
    approach = (displacement(-1)[:, :, None] * heading).sum(3) / np.linalg.norm(heading, axis=3).clip(min=1.0)
    approach = approach * true_opp
    state = pack(
        *[max_(s[..., j]) for j in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 25)],
        snap[:, :, 5] / 100,
        snap[:, :, 7] / 5000,
        speed,
        oldspeed,
        rotation_abs.clip(0, 50) / 50,
        max_(approach),
        max_(turn * aligned),
        max_(aligned),
        max_(aim * near * turn),
        max_(near * approach),
        max_(rival * approach),
        max_(s[..., 24]),
        actor.T < 5,
    )

    def items(j):
        usable = ready[:, j]
        return pack(
            usable,
            holding[:, j] == 1,
            holding[:, j] == 2,
            holding[:, j] == 4,
            gear[:, j, :, 2],
            usable * max_(aim),
            usable * max_(visible),
            usable * hspeed,
        )

    def geometry(reverse_time):
        source = "back" if reverse_time else "x"
        velocity = "reverse" if reverse_time else "forward"
        g = f[source][:, linked]
        opening = g[..., 2]
        shifted = f[velocity].reshape(n, 10, 5, -1)
        direct = pack(
            *[max_(g[..., i]) for i in (1, 2, 3, 4, 5, 7, 8)],
            max_(opening * aim),
            max_(opening * rival),
            max_(opening * near),
            max_(aim * shifted[..., 1]),
            max_(rival * shifted[..., 1]),
            max_(aim * opening * turn),
            max_(g[..., 4] * near),
            max_(g[..., 4] * aim),
            max_(opening * aim) * ready[:, -1],
            max_(opening * rival) * ready[:, -1],
        )
        return direct, opening

    direct, opening = geometry(False)
    back, reverse_open = geometry(True)

    def support(path, wrong=False):
        # Each candidate's best angle, allowing the ally facing the same
        # enemy to differ per opponent. Wrong permutes opposing identities
        # on the ally side only.
        use = ready[:, -1, :, None]
        exposure = near * (0.25 + 0.75 * rival) + 0.5 * reverse + 0.5 * path * rival
        chance = (near * aim + visible * 0.5 + path * aim * 0.5) * (0.25 + 0.75 * use)
        if wrong:
            columns = shift(live[:, :5])
            rows = shift(live[:, 5:])
            alter = np.where((actor < 5)[None], rows[:, None], columns[:, None])

        def strongest(m):
            if wrong:
                m = np.take_along_axis(m, alter, axis=2)
            return (m[:, peer] * mate[:, :, :, None]).max(2)

        risk = strongest(exposure)
        guard = strongest(chance)
        return pack(
            max_(risk),
            max_(guard),
            max_(risk * chance),
            max_(guard * chance),
            max_(risk * exposure),
            max_(guard * exposure),
            max_(chance * strongest(path)),
            max_(path * strongest(path)),
        )

    def concat(*a):
        return np.concatenate(a, axis=2)

    lanes = support(opening)
    forms = dict(
        current=concat(state, items(-1)),
        motion=concat(state, items(-1), direct),
        lanes=concat(state, items(-1), direct, lanes),
        other=concat(state, items(-1), direct, support(opening, True)),
        reverse=concat(state, items(-1), back, support(reverse_open)),
        previous=concat(state, items(-3), direct, lanes),
        unarmed=concat(state, direct, lanes),
    )
    report = z["packet"][:, other, actor]
    # The ten bins span -79..0. A previous report is -47..-16, ending
    # before the final quarter-second yaw measurement.
    listeners = np.concatenate([shift(live[:, :5]), shift(live[:, 5:]) + 5], axis=1)

    def sound(key):
        before = key == "earlier"
        step = report[..., 0:4] if before else report[..., 4:8]
        if key == "wrong_ear":
            step = step[ix[:, None], listeners]
        if key == "speed":
            speed = np.linalg.norm(np.diff(pos[:, 9:14, :, :2], axis=1), axis=3) * 8
            step = (speed.transpose(0, 2, 1)[:, other] >= 145) & (near[..., None] >= np.exp(-1100 / 900))
        seen = step.any(3) & true_opp
        count = step.mean(3) * true_opp
        face, change = rotation(-7) if before else (aligned, turn)
        hidden = visible == 0
        z["audible_" + key] = seen.any(2)
        return pack(
            max_(seen),
            max_(count),
            max_(seen * near),
            max_(seen * hidden),
            max_(seen * wall),
            max_(seen * smoke),
            max_(seen * face),
            max_(seen * change),
            max_(seen * face * change),
            max_(seen * turn * opening),
            max_(seen * aim),
            max_(seen * rival),
            max_(seen * opening),
            max_(seen * aim * opening),
            max_(count * aim),
        )

    for key in ["react", "earlier", "wrong_ear", "speed"]:
        forms[key] = concat(forms["lanes"], sound(key))

    def aggregate(arr):
        f = arr * live[:, :, None]
        return np.c_[f.max(1), f.sum(1)]

    context = np.c_[
        z["frame"].seconds.to_numpy(),
        live.sum(1),
        np.minimum(-z["history"], 512),
        aggregate(forms["current"][:, :, [0, 1, 3, 4, 8, 10, 12, 14, 20, 24, 30]]),
        aggregate(direct[:, :, [1, 3, 5, 7, 9, 12]]),
    ]
    summary = np.c_[
        aggregate(lanes[:, :, [0, 1, 2, 3, 5]]), aggregate(forms["react"][:, :, -15:][:, :, [0, 1, 2, 6, 7, 8, 10, 13]])
    ]
    # Exploratory: can prior discharges or the weapon family explain
    # consistent differences in who breaks the lull?
    with np.load(OUT / "costhurt-local.npz") as data:
        ix0 = np.searchsorted(data["r"], z["absolute"])
        np.testing.assert_array_equal(data["r"][ix0], z["absolute"])
        group = family(data["held"][ix0])
    ammo = gear[:, -1, :, 1].clip(min=0)
    guns = pack(
        *[(group == k) for k in range(1, 9)],
        ammo.clip(max=35) / 35,
        (ammo < 5) & ready[:, -1],
        ready.mean(1),
        ready[:, -1] & ~ready[:, -2],
        (holding == 2).mean(1),
        (holding == 1).mean(1),
        ready[:, -1] * max_(smoke),
    )
    log = np.load(OUT / "popfire-local.npz")["events"]
    shots = log[(log[:, 2] >= 0) & (log[:, 4] == 1) & (log[:, 5] == 2)]
    r = z["r"]
    l, h = np.searchsorted(shots[:, 0], [r, r + 1])
    count = h - l
    row = np.repeat(ix, count)
    loc = np.arange(len(row)) + (l + count - count.cumsum())[row]
    lag = z["tick"][row] - shots[loc, 1]

    def prior(start):
        active = (lag >= start) & (lag < start + 256)
        idx = (row[active], shots[loc[active], 2])
        seen = np.zeros_like(live, float)
        np.add.at(seen, idx, 1)
        recent = np.zeros_like(seen)
        np.maximum.at(recent, idx, np.exp((start - lag[active]) / 128))
        return pack(
            seen > 0,
            np.log1p(seen),
            recent,
            recent * ready[:, -1],
            recent * speed,
            recent * max_(smoke),
            recent * max_(near),
            recent * max_(wall),
        )

    noise = prior(64)
    forms.update(
        guns=concat(forms["lanes"], guns),
        peer_gun=concat(forms["lanes"], guns[ix[:, None], listeners]),
        repeat=concat(forms["lanes"], guns, noise),
        stale=concat(forms["lanes"], guns, prior(320)),
        peer_fire=concat(forms["lanes"], guns, noise[ix[:, None], listeners]),
    )
    z.update(
        family=group,
        recent=noise[:, :, 0],
        ready=ready[:, -1],
        screen=max_(visible),
        aligned=max_(aim),
        open=max_(opening),
        prior=max_(s[..., 7]),
        common=lanes[:, :, 2],
        reference=state,
    )
    return forms, context, summary


def incidence(cv, y, context, summary):
    # Explicitly model inactivity until +64 and occurrence after that
    # landmark. Refit each forecast entirely within its training fold.
    n = len(context)
    result = {}
    context_all = np.c_[context, summary]
    for key, folds in cv.items():
        probs = {}
        for label, train, base in [
            ("opening", np.ones(n, bool), context),
            ("quiet", np.ones(n, bool), context),
            ("later", y["quiet"], context),
            ("rich", y["quiet"], context_all),
        ]:
            target = y["quiet"] if label == "quiet" else y["opening"]
            q = np.zeros(n)
            for a, b in folds:
                x = base[a & train]
                mean, sd = x.mean(0), x.std(0).clip(min=0.025)
                xx = np.c_[np.ones(len(x)), np.clip((x - mean) / sd, -5, 5)]
                beta = logistic(xx, target[a & train], penalty=130)
                q[b] = expit(beta[0] + np.clip((base[b] - mean) / sd, -5, 5) @ beta[1:])
            probs[label] = q
        result[key] = dict(
            raw=probs["opening"], later=probs["quiet"] * probs["later"], rich=probs["quiet"] * probs["rich"]
        )
    return result


def roles(z, y, forms, cv):
    p = {k: {} for k in cv}
    for key, x in forms.items():
        for s, folds in cv.items():
            if s != "strict" and key not in ("current", "motion", "lanes", "react", "speed", "guns", "repeat"):
                continue
            role = np.zeros_like(z["live"], float)
            for tr, te in folds:
                keep = tr & y["opening"]
                coef = fit(x[keep], z["live"][keep], z["truth"][keep])
                logits = x[te] @ coef
                role[te] = softmax(np.where(z["live"][te], logits, -np.inf), axis=1)
            np.testing.assert_allclose(role.sum(1), 1)
            p[s][key] = role
        print(key, flush=True)
    return p


def aftermath(z, y, forms, cv):
    labels = ["own", "ally", "personal", "fatal", "counter", "join", "loss", "won", "initiative", "convert"]
    # Each hypothetical first shooter's role is evaluated from the
    # trajectory preceding the original read. At inference, that shooter
    # is not observed. Marginalise using the previously trained ranking.
    out = {}
    i = z["actor"]
    for split, folds in cv.items():
        out[split] = {}
        for key in ["current", "motion", "lanes", "react", "repeat"]:
            if split != "strict" and key not in ("current", "lanes"):
                continue
            # Reduce collinearity and use all physical terms when comparing
            # with the optional steps and alignment context.
            x = forms[key]
            values = np.zeros((len(x), 10, len(labels)), dtype="f")
            for a, b in folds:
                tr = a & y["opening"]
                t = x[tr, i[tr]].astype(float)
                mean, sd = t.mean(0), t.std(0).clip(min=0.06)
                xx = np.c_[np.ones(len(t)), np.clip((t - mean) / sd, -5, 5)]
                vv = np.clip((x[b] - mean) / sd, -5, 5)
                beta = np.stack([logistic(xx, y[name][tr], penalty=120) for name in labels], 1)
                values[b] = expit(beta[0] + vv @ beta[1:])
            out[split][key] = {name: values[:, :, j] for j, name in enumerate(labels)}
    return out


def score(z, y, clocks, p, after):
    rows = []
    n = len(z["r"])
    all_ = np.ones(n, bool)
    opener = y["opening"]
    actual = z["truth"].astype(float)
    shooter = z["actor"]
    ready = z["ready"] & z["live"]
    radio = z["audible_react"] & z["live"]
    differing = (ready.sum(1) > 0) & (ready.sum(1) < z["live"].sum(1))
    active = (radio.sum(1) > 0) & (radio.sum(1) < z["live"].sum(1))

    def compare(split, scope, label, mask, target, models, pairs):
        hits = target[mask]
        cnt = len(hits)
        scores = {}
        for key, v in models.items():
            q = v[mask]
            gap = q - hits
            if gap.ndim > 1:
                loss = (gap**2).sum(1) + gap.sum(1) ** 2
                selected = hits[np.arange(cnt), q.argmax(1)].sum()
            else:
                loss = gap**2
                selected = np.nan
            scores[key] = (loss, q.sum() / cnt, selected)
        diff = np.column_stack([scores[u][0] - scores[v][0] for u, v in pairs])
        ci = intervals(z["frame"].iloc[mask], np.ones(cnt) / cnt, diff)
        for j, (base, key) in enumerate(pairs):
            prior = scores[base]
            value = scores[key]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    target=label,
                    base=base,
                    model=key,
                    n=cnt,
                    events=int(hits.sum()),
                    rate=hits.sum() / cnt,
                    prob=value[1],
                    top=value[2],
                    previous=prior[2],
                    brier=value[0].mean(),
                    reference=prior[0].mean(),
                    gain=diff[:, j].mean(),
                    series=ci["series_n"][j],
                    up=ci["series_up"][j],
                    low=ci["series_low"][j],
                    high=ci["series_high"][j],
                    omit=ci["series_omit_min"][j],
                )
            )

    for split, roleset in p.items():
        rate = clocks[split]
        strict = split == "strict"
        pairs = [
            ("lanes", "react"),
            ("motion", "lanes"),
            ("current", "motion"),
            ("speed", "react"),
            ("lanes", "guns"),
            ("guns", "repeat"),
        ]
        if strict:
            pairs += [
                ("other", "lanes"),
                ("previous", "lanes"),
                ("reverse", "lanes"),
                ("unarmed", "lanes"),
                ("earlier", "react"),
                ("wrong_ear", "react"),
                ("peer_gun", "guns"),
                ("stale", "repeat"),
                ("peer_fire", "repeat"),
            ]
        models = {k: rate["raw"][:, None] * v for k, v in roleset.items()}
        compare(split, "all", "first", all_, actual, models, pairs)
        compare(split, "active", "first", active, actual, models, pairs)
        compare(split, "opening_only", "first", opener, actual, roleset, pairs)
        if strict:
            compare(split, "mixed_ready", "first", differing, actual, models, pairs)
        compare(split, "all", "occurrence", all_, opener, rate, [("raw", "later"), ("later", "rich")])
        timing = {k: v[:, None] * roleset["lanes"] for k, v in rate.items()}
        timing["combined"] = rate["later"][:, None] * roleset["repeat"]
        compare(
            split,
            "all",
            "joint_clock",
            all_,
            actual,
            timing,
            [("raw", "later"), ("later", "rich"), ("raw", "combined"), ("later", "combined")],
        )
        context = after[split]
        effects = [("current", "lanes")]
        if strict:
            effects += [("current", "motion"), ("motion", "lanes"), ("lanes", "react"), ("lanes", "repeat")]
        for event in context["lanes"]:
            useful = y[event]
            # On every clock, compare actor-conditional outcome fits with
            # fixed timing and shooter role probabilities.
            forecasts = {k: w[event] * models["lanes"] for k, w in context.items()}
            compare(split, "named", event, all_, actual * useful[:, None], forecasts, effects)
            compare(split, "integrated", event, all_, useful, {k: v.sum(1) for k, v in forecasts.items()}, effects)
            retrospective = {k: w[event][np.arange(n), shooter] for k, w in context.items()}
            compare(split, "actual_actor", event, opener, useful, retrospective, effects)
    return rows


def counts(y, m):
    return {k: int((v & m).sum()) for k, v in y.items() if k not in ("quiet", "pre")}


def record(z, y, i, j, prob, reference, tag):
    frame = z["frame"].iloc[i]
    actual = z["actor"][i]
    print(
        tag,
        frame["demo"],
        "round",
        frame["round"],
        "time",
        frame["seconds"],
        "row",
        z["absolute"][i],
        "tick",
        z["tick"][i],
        "call",
        slot(j),
        "p",
        round(float(prob), 3),
        "prior",
        round(float(reference), 3),
        "ready",
        int(z["ready"][i, j]),
        "cue",
        int(z["audible_react"][i, j]),
        "view",
        int(z["screen"][i, j]),
        "path",
        round(float(z["open"][i, j]), 2),
        "gun",
        z["family"][i, j],
        "recent",
        z["recent"][i, j],
        "fire",
        slot(actual),
        z["start"][i],
        "next",
        slot(z["joiner"][i]),
        z["tick2"][i],
        "hp",
        z["hp"][i],
        "damage",
        slot(z["shooter"][i]),
        slot(z["victim"][i]),
        z["hit"][i],
        "death",
        z["death"][i, j],
        "t_win",
        frame["win"],
    )


def reviews(z, y, q, rank, after):
    rows = []
    n = len(z["r"])
    all_ = np.ones(n, bool)
    rows.append(dict(split="strict", scope="sample", target="all", n=n, **counts(y, all_)))
    for key in ["current", "motion", "lanes", "react", "repeat", "combined"]:
        actor = rank["repeat" if key == "combined" else key]
        forecast = q["later" if key == "combined" else "raw"][:, None] * actor
        i = np.arange(n)
        j = forecast.argmax(1)
        chance = forecast.max(1)
        match = z["truth"][i, j]
        for level in (0.10, 0.15, 0.20):
            ix = first(z, chance, level)
            if not len(ix):
                continue
            hit = np.zeros(n, bool)
            hit[ix] = match[ix]
            selected = int(hit.sum())
            lead = z["start"][hit] / 64
            rows.append(
                dict(
                    split="strict",
                    scope="call",
                    target="first",
                    model=key,
                    threshold=level,
                    n=len(ix),
                    events=selected,
                    rate=match[ix].mean(),
                    prob=chance[ix].mean(),
                    missed=len(ix) - selected,
                    wrong=int(y["opening"][ix].sum() - selected),
                    before=int((~y["quiet"][ix]).sum()),
                    lead=np.median(lead) if selected else np.nan,
                    **counts(y, hit),
                )
            )
            if key in ("lanes", "combined") and level == 0.10:
                for subset in [hit & y["fatal"], hit & y["personal"], hit & y["join"], ~hit & y["opening"]]:
                    good = ix[subset[ix]]
                    if not len(good):
                        continue
                    order = np.argsort(chance[good] + 0.05 * z["audible_react"][good, j[good]])
                    for u in good[order[-2:]]:
                        record(z, y, u, j[u], chance[u], rank["current"][u, j[u]] * q["raw"][u], key)
    # Descriptive contrasts selected only among actual preemptive shots.
    # Their expectation is not identifiable before the shot is known.
    idx = np.arange(n)
    who = z["actor"]
    active = z["audible_react"][idx, who]
    for name, flag in [
        ("all", all_),
        ("step", active),
        ("no_step", ~active),
        ("helper", y["join"]),
        ("rival", y["counter"]),
        ("no_join", ~(y["counter"] | y["join"])),
    ]:
        m = flag & y["opening"]
        rows.append(
            dict(
                split="strict", scope="observed", target=name, n=m.sum(), rate=y["initiative"][m].mean(), **counts(y, m)
            )
        )
    return rows


def main():
    z, f = sample()
    y = events(z)
    forms, ctx, summ = features(z, f)
    cv = plans(z)
    q = incidence(cv, y, ctx, summ)
    p = roles(z, y, forms, cv)
    a = aftermath(z, y, forms, cv)
    rows = score(z, y, q, p, a)
    rows += reviews(z, y, q["strict"], p["strict"], a["strict"])
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "scheelitecue.csv", index=False, float_format="%.10g")
    part = (tab.scope == "all") & (tab.split == "strict")
    print(
        tab.loc[part, ["target", "base", "model", "events", "top", "brier", "reference", "gain", "low", "high"]]
        .round(7)
        .to_string(index=False)
    )
    print(
        tab.loc[
            tab.scope == "call",
            ["model", "threshold", "n", "events", "rate", "prob", "lead", "own", "opponent", "loss"],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
