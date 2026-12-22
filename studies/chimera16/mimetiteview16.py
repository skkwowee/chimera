"""Mimetite. Is teammate follow-through a new reaction or an ongoing volley?

Development only. Use Adamite Fixed. One focal player has an estimated
anonymous single contact after a teammate's fresh wound, with no firing in
the preceding 32 ticks. Read eight ticks later if the focal player is
still alive, active and unfired. Do not require the contact to persist.
Every other living teammate, including the original wounded player if
alive, is a candidate to assist. One case per focal player and round.
The same candidate can occur for different focal players.

Fresh means the candidate did not fire in the 32 ticks through reading.
Recent means at least one such discharge, not necessarily a continuing
fight. Rapid requires a gap of at most 12 ticks from the final previous
discharge to the first subsequent one. That gap uses the future and is
descriptive only. Check 16 and 64 ticks of quiet too. New screen excludes
an estimated screen at the preceding sample. Fire and Assist mean
discharge and damage to the original contact by the candidate in the
following 40 ticks and strictly before focal death. Opening additionally
requires the first such discharge to deal damage immediately.
Any counts positive firearm damage to any opposing player. Other
counts that to a different rival. Both include only timely damage. Trade
requires candidate gun kill on this rival after the rival gun-killed the
wounded teammate since injury and strictly before focal death. Shooter
health, damage source and trigger sequence can differ across episodes.

Mate controls focal movement, health, fire, 3D aim, public counts and
candidate motion, health, equipment and anonymous screens. History adds
individual prior discharges. Match adds anonymous angular agreement as
in Adamite. Match controls use a bearing rotated by 45 degrees, previous
teammate screen and the next living teammate's match in cyclic slot order
(self fallback). Audio adds candidate and focal estimated step and gun
bearings as in Scorodite. Gun and Step isolate those channels, Old uses
reports eight ticks earlier. Stage multiplies forecast fire probability
by damage conversion given fire, trained on training discharges only.
Actual rival identity, ongoing damage and confirmed overlap are labels
or retrospective groups only. No inferred perception or coordination.

Primary test Match vs History for Assist among fresh candidates. Report
recent and fresh cases separately. Forecast episode assistance via an
independence approximation across candidates and against a direct model
of aggregated features. Gated fits each assistance target only
where an eligible candidate exists and fixes all other risks to zero.
Adamite refits the prior pooled anonymous team and audio model.
Keep episodes with no living teammates. For
survival and round win, integrate 4 possible assist patterns (neither,
fresh, recent, both) with predicted probabilities only. The event of
assistance requires surviving until it happens. Also compare outcomes
at a second landmark 16 ticks after reading among active survivors,
using only assistance through that landmark and outcomes after.
Late survival lasts to 64 ticks after reading. Updated conditions on
public player counts, friendly health, focal status, firing and estimated
sight through the landmark. Fire adds fresh and recent discharges.
Damage adds confirmed earlier assistance as a spectator diagnostic. This
comparison is descriptive and does not remove selection or confounding.

Strict excludes teams, event and map. Teams permits maps. Maps excludes
map only. Forecasts are fixed for 5000 series resamples. Positive gain
means lower Brier. Calls select at most one candidate per round at the
earliest threshold crossing, tie by highest forecast then first row.
Lead is seconds from reading to timely damage. Replay times are absolute
ticks and team slots one-based. All results exploratory.
"""

import numpy as np
import pandas as pd
from adamiteview16 import (
    OUT,
    RANGES,
    bootstrap,
    contacts,
    designs,
    direction,
    events,
    first,
    folds,
    load,
    logits,
    match,
    norm,
    read,
    reports,
    sample,
    scale,
    views,
    window,
    wrap,
)
from scipy.special import expit
from seranditeview16 import agreement, bearing, listen, motion, precision

FILE = OUT / "mimetiteview.csv"
SLOTS = np.arange(10)[None, :]


def activity(z, q, u, j):
    r, now, focal, who = [q[k] for k in ("r", "now", "j", "who")]
    a, e = window(z["raw"], r, now - 64, 104)
    _, tick, src, dst, gun, event, hp = e.T
    dt = tick - now[a]
    index = np.full((len(r), 10), -1)
    index[u, j] = np.arange(len(j))
    h = index[a, src.clip(min=0)]
    allowed = (h >= 0) & (src >= 0) & (gun == 1)
    fire = allowed & (event == 2)
    past = fire & (dt <= 0)
    timely = (dt > 0) & (tick < z["fall"][r[a], focal[a]])
    touch = timely & allowed & (dst == who[a])
    damage = touch & (event == 0) & (hp > 0)
    kill = touch & (event == 1)
    trade = kill & q["can_trade"][a] & (tick > q["at"][a] + q["victim"][a])

    def when(mask):
        delay = np.full(len(j), 999)
        np.minimum.at(delay, h[mask], dt[mask])
        return delay

    shot = when(timely & fire)
    hit = when(damage)
    back = np.full(len(j), 999)
    np.minimum.at(back, h[past], -dt[past])
    prior = []
    for width in (8, 16, 32, 64):
        count = np.bincount(h[past & (dt > -width)], minlength=len(j))
        prior.extend([count, count > 0])
    history = np.column_stack([*prior, back.clip(max=64), np.exp(-back / 8)])
    rapid = back + shot <= 12
    opponent = timely & allowed & (event == 0) & (hp > 0) & (dst >= 0) & (src // 5 != dst // 5)
    targets = dict(
        any_damage=when(opponent) <= 40,
        other=when(opponent & ~touch) <= 40,
        fire=shot <= 40,
        assist=hit <= 40,
        opening=(hit == shot) & (hit <= 40),
        kill=when(kill) <= 40,
        trade=when(trade) <= 40,
        early=hit <= 16,
    )
    assert (targets["assist"] <= targets["fire"]).all()
    np.testing.assert_array_equal(targets["any_damage"], targets["assist"] | targets["other"])
    assert (targets["trade"] <= targets["kill"]).all()
    return history, targets, dict(back=back, rapid=rapid, shot=shot, hit=hit)


def sound(z, b, q, u, j, angle, focal_angle, age):
    n = len(u)
    banks = np.zeros((len(q["r"]), 5, 2, 4, 2))
    for t in np.unique(age):
        ids = np.flatnonzero(age == t)
        banks[ids] = listen(b, z["raw"], q["u"][ids], t)

    def channels(cues, heading):
        on = norm(cues) > 1e-5
        active = on.any(2)
        sector = bearing(cues)[np.arange(n)[:, None], np.arange(2), on.argmax(2)]
        gap = 30 * np.rint(wrap(sector - heading[:, None]) / 30)
        return np.c_[active, on.sum(2), agreement(gap, 0) * active, (abs(gap) <= 30) & active]

    return np.c_[channels(banks[u, j % 5], angle), channels(banks[u, q["j"][u] % 5], focal_angle)]


def assemble():
    d, z = load()
    b = read()
    rows = []
    view, wall = views(d, z, b)
    t = events(z, b, contacts(d, z, b, view, rows))
    q, s, x, a, m = sample(d, z, b, t, view, wall, 8, rows)
    base = designs(q, x, a, a)["aim"]
    r, f, k = [q[t] for t in ("r", "j", "k")]
    n = len(r)
    w = np.arange(n)
    age = q["age"] + 8

    def pose(offset):
        idx = b["off"].searchsorted(age + offset)
        np.testing.assert_array_equal(b["off"][idx], age + offset)
        return b["x"][q["u"], idx]

    now, old, prior = pose(0), pose(-8), pose(-16)
    allies = f[:, None] // 5 == SLOTS // 5
    mates = allies & (f[:, None] != SLOTS) & (now[:, :, 5] > 0)
    u, j = np.where(mates)
    history, truth, meta = activity(z, q, u, j)
    sight = view[q["u"], k + 1]
    prev = view[q["u"], k]
    v = sight.any(2)
    v0 = prev.any(2)
    cur = reports(now, sight, allies)
    previous = reports(old, prev, allies)
    head, az, el = cur
    axis = direction(az[w, f], el[w, f])
    points = head[w, f, None, :] + axis[:, None] * RANGES[None, :, None]

    def pairing(data, visible, turn):
        ok, cross, err = match(axis, points, (*data, visible & mates & v[w, f, None]), turn)
        return np.c_[ok[u, j], (ok & cross)[u, j], np.exp(-err[u, j] / 8)]

    actual = pairing(cur, v, 0)
    stale = pairing(previous, v0, 0)
    rotated = pairing(cur, v, 45)
    nxt = np.roll(np.arange(len(u)), -1)
    _, start = np.unique(u, return_index=True)
    nxt[np.r_[start[1:] - 1, len(u) - 1]] = start
    np.testing.assert_array_equal(u[nxt], u)
    actor = now[u, j]
    before = old[u, j]
    me = now[u, f[u]]
    motion_x = motion(actor, before, prior[u, j])[1]
    center = precision(now[u], sight[u, j], j, actor[:, 3], actor[:, 4])
    dist = norm(actor[:, :3] - me[:, :3])
    on = v[u, j]
    earlier = v0[u, j]
    cues = sound(z, b, q, u, j, actor[:, 3], me[:, 3], age)
    old_cues = sound(z, b, q, u, j, before[:, 3], old[u, f[u], 3], age - 8)
    other = np.c_[
        actor[:, 5:12],
        actor[:, 14] > 0,
        dist.clip(max=2048),
        np.exp(-dist / 500),
        motion_x,
        center,
        on,
        earlier,
        sight[u, j].sum(1),
        q["i"][u] == j,
        (actor[:, 5] < before[:, 5]),
        agreement(actor[:, 3], me[:, 3]),
    ]
    mate = np.c_[base[u], other]
    recent = np.c_[mate, history]
    full = np.c_[recent, actual]
    features = dict(
        mate=mate,
        history=recent,
        match=full,
        wrong=np.c_[recent, actual[nxt]],
        rotated=np.c_[recent, rotated],
        stale=np.c_[recent, stale],
        audio=np.c_[full, cues],
        old=np.c_[full, old_cues],
        gun=np.c_[full, cues[:, 1::2]],
        step=np.c_[full, cues[:, ::2]],
    )
    assert all(np.isfinite(value).all() for value in features.values())
    fresh = meta["back"] >= 32
    overlap = sight[u, j, q["who"][u]]
    meta.update(
        u=u,
        j=j,
        fresh=fresh,
        on=on,
        earlier=earlier,
        matched=actual[:, 0] > 0,
        overlap=overlap,
        current=overlap & sight[u, f[u], q["who"][u]],
        injured=q["i"][u] == j,
        age=age[u],
        first=m["first"][u],
        multi=nxt != np.arange(len(u)),
    )

    # Aggregate current candidate reports without conditioning on future fire.
    def count(flag):
        return np.bincount(u, flag.astype(float), minlength=n)

    def aggregate(status):
        support = status & meta["matched"]
        return np.c_[
            count(status),
            count(status & on),
            count(status & earlier),
            count(support),
            count(support & (actual[:, 1] > 0)),
            count(support & (center[:, 1] > 0)),
            count(status & (center[:, 1] > 0)),
            count(status & (motion_x[:, 0] <= 60)),
            count(status & (dist <= 640)),
            count(status & (actor[:, 5] <= 35)),
            count(status & (cues[:, 1] > 0)),
            count(status & (cues[:, 0] > 0)),
        ]

    direct = np.c_[base, aggregate(fresh), aggregate(~fresh)]
    # Rebuild Adamite Audio to compare against a strong direct baseline.
    gap = abs(wrap(az[u, j] - actor[:, 3]))
    peer_controls = np.c_[
        mates.any(1),
        count(on),
        count(earlier),
        count(on & earlier),
        count(on & (gap <= 10)),
        count(on & (dist <= 640)),
        count(on & (motion_x[:, 0] <= 60)),
        count(on & (actor[:, 5] <= 35)),
    ]
    aligned = meta["matched"]
    score = np.full(n, np.exp(-180 / 8))
    np.maximum.at(score, u, actual[:, 2])
    joint = np.c_[
        count(aligned) > 0, count(aligned), count(actual[:, 1] > 0) > 0, count(aligned & (dist <= 640)) > 0, score
    ]
    focal_cues = x["audio"][:, x["stop"].shape[1] :]
    np.testing.assert_allclose(focal_cues[u], cues[:, 8:])
    q["adamite"] = np.c_[base, peer_controls, joint, focal_cues]
    focal = q["j"]
    alive = z["fall"][r, focal] - q["now"]
    later = pose(16)
    live = later[:, :, 5] > 0
    focal_state = later[w, focal]
    post = np.c_[
        focal_state[:, 5:12],
        focal_state[:, 14] > 0,
        (live & allies).sum(1),
        (live & ~allies).sum(1),
        (later[:, :, 5] * allies).sum(1),
        q["lag"] <= 16,
        view[q["u"], k + 3, focal].any(1),
    ]
    q.update(post=post, focal_alive=alive, landmark=(alive > 16) & (z["end"][r] - q["now"] > 16), won=s["win"])
    return d, rows, q, meta, truth, features, direct


def episodes(q, m, y):
    u = m["u"]
    n = len(q["r"])

    def any_case(v):
        return np.bincount(u[v], minlength=n) > 0

    fresh = m["fresh"]
    status = {}
    for key, mask in (("fresh", fresh), ("recent", ~fresh)):
        status[key] = any_case(mask & y["assist"])
        status[key + "_early"] = any_case(mask & y["early"])
        status[key + "_fire"] = any_case(mask & y["fire"])
        status[key + "_opening"] = any_case(mask & y["opening"])
    alive = q["focal_alive"] > 40
    status.update(
        assist=any_case(y["assist"]),
        safe=alive,
        win=q["won"],
        secure=alive & any_case(y["assist"]),
        trade=any_case(y["trade"]),
    )
    np.testing.assert_array_equal(status["fresh"] | status["recent"], status["assist"])
    assert (status["fresh_early"] <= status["fresh"]).all() and (status["recent_early"] <= status["recent"]).all()
    return status


def aggregate(prob, u, mask, n):
    none = np.ones(n)
    np.multiply.at(none, u[mask], 1 - prob[mask])
    return 1 - none


def refit(q, m, y, x, direct, truth, group, cv):
    labels = np.column_stack(list(y.values())).astype(float)
    team = np.column_stack(list(truth.values())).astype(float)
    index = list(y).index("assist")
    shot = list(y).index("fire")
    u = m["u"]
    n = len(q["r"])
    p = {key: np.full_like(labels, np.nan) for key in [*x, "stage", "separate"]}
    out = {
        key: np.full_like(team, np.nan) for key in ("direct", "gated", "actor", "stage", "separate", "mixed", "adamite")
    }
    state = truth["fresh"].astype(int) + 2 * truth["recent"].astype(int)
    for train, test in cv:
        tr, te = train[group], test[group]
        left, right = tr[u], te[u]
        assert not (tr & te).any() and np.isnan(p["mate"][right]).all()
        for name, val in x.items():
            a, b = scale(val, left, right)
            p[name][right] = expit(b @ logits(a, labels[left], steps=14))
            if name == "audio":
                firing = y["fire"][left]
                conditional = expit(b @ logits(a[firing], labels[left][firing], steps=14))
                p["stage"][right] = p[name][right, shot, None] * conditional
                p["stage"][right, shot] = p[name][right, shot]
                for eligible in (m["fresh"], ~m["fresh"]):
                    chosen = eligible[right]
                    p["separate"][np.flatnonzero(right)[chosen]] = expit(
                        b[chosen] @ logits(a[eligible[left]], labels[left & eligible], steps=14)
                    )
        a, b = scale(direct, tr, te)
        out["direct"][te] = expit(b @ logits(a, team[tr], steps=14))
        out["gated"][te] = out["direct"][te]
        la, lb = scale(q["adamite"], tr, te)
        out["adamite"][te] = expit(lb @ logits(la, team[tr], steps=14))
        for target, status in (("fresh", m["fresh"]), ("recent", ~m["fresh"]), ("assist", u >= 0)):
            eligible = np.bincount(u[status], minlength=n) > 0
            ta, tb = scale(direct, tr & eligible, te & eligible)
            column = list(truth).index(target)
            out["gated"][te, column] = 0
            out["gated"][te & eligible, column] = expit(tb @ logits(ta, team[tr & eligible][:, [column]], steps=14))[
                :, 0
            ]
        for name, key in (("actor", "audio"), ("stage", "stage"), ("separate", "separate")):
            pred = p[key][:, index]
            fresh = aggregate(pred, u, right & m["fresh"], n)[te]
            recent = aggregate(pred, u, right & ~m["fresh"], n)[te]
            scenarios = np.c_[(1 - fresh) * (1 - recent), fresh * (1 - recent), (1 - fresh) * recent, fresh * recent]
            np.testing.assert_allclose(scenarios.sum(1), 1)
            out[name][te] = out["direct"][te]
            for target, value in (("fresh", fresh), ("recent", recent), ("assist", 1 - scenarios[:, 0])):
                out[name][te, list(truth).index(target)] = value
            if key == "audio":
                branches = np.eye(4) * 8
                beta = logits(np.c_[a, branches[state[tr]]], team[tr], steps=14)
                conditional = expit((b @ beta[:-4])[:, None, :] + 8 * beta[-4:][None, :, :])
                out["mixed"][te] = (conditional * scenarios[:, :, None]).sum(1)
    assert all(np.isfinite(z).all() for z in [*out.values(), *p.values()])

    def by_name(data, labels):
        return {k: dict(zip(labels, a.T, strict=True)) for k, a in data.items()}

    return by_name(p, y), by_name(out, truth)


def stats(rows, q, m, y, truth):
    u = m["u"]
    fresh = m["fresh"]
    active = ~fresh
    proxy = m["matched"]
    shown = m["on"]
    actors = dict(
        all=u >= 0,
        fresh=fresh,
        recent=active,
        rapid=m["rapid"],
        interrupted=active & ~m["rapid"],
        fresh16=m["back"] >= 16,
        fresh64=m["back"] >= 64,
        new_screen=shown & ~m["earlier"],
        matched=proxy,
        fresh_match=fresh & proxy,
        recent_match=active & proxy,
        fresh_other=fresh & shown & ~proxy,
        recent_other=active & shown & ~proxy,
        fresh_new=fresh & shown & ~m["earlier"],
        recent_new=active & shown & ~m["earlier"],
        fresh_delay=fresh & (m["shot"] > 8) & (m["shot"] <= 40),
        fresh_fast=fresh & (m["shot"] <= 8),
        fresh_hidden=fresh & ~shown,
        recent_hidden=active & ~shown,
    )
    for scope, mask in actors.items():
        support = mask & y["assist"]
        rows.append(
            dict(
                kind="candidate",
                scope=scope,
                n=mask.sum(),
                episodes=len(np.unique(u[mask])),
                rounds=len(np.unique(q["r"][u[mask]])),
                **{k: v[mask].sum() for k, v in y.items()},
                visible=m["overlap"][mask].sum(),
                matched=proxy[mask].sum(),
                lead=np.median(m["hit"][support]) / 64 if support.any() else np.nan,
            )
        )
    all_cases = q["j"] >= 0
    for scope, mask in dict(
        all=all_cases,
        fresh=truth["fresh"],
        recent=truth["recent"],
        both=truth["fresh"] & truth["recent"],
        none=~truth["assist"],
        first=np.isin(np.arange(len(all_cases)), first(q["r"], q["now"], np.zeros(len(all_cases)), all_cases)),
    ).items():
        rows.append(
            dict(
                kind="episode",
                scope=scope,
                n=mask.sum(),
                rounds=len(np.unique(q["r"][mask])),
                **{k: v[mask].sum() for k, v in truth.items()},
            )
        )


def landmark_models(q, m, truth, direct, group, cv):
    keep = q["landmark"]
    future = dict(safe64=q["focal_alive"] > 64, win=truth["win"])
    n = len(keep)

    def happened(mask):
        return np.bincount(m["u"][mask], minlength=n) > 0

    early = m["shot"] <= 16
    fresh = happened(m["fresh"] & early)
    recent = happened(~m["fresh"] & early)
    assert (truth["fresh_early"] <= fresh).all() and (truth["recent_early"] <= recent).all()
    updated = np.c_[direct, q["post"]]
    firing = np.c_[updated, fresh, recent]
    forms = dict(
        initial=direct, updated=updated, fire=firing, damage=np.c_[firing, truth["fresh_early"], truth["recent_early"]]
    )
    out = {name: np.full((n, 2), np.nan) for name in forms}
    target = np.column_stack(list(future.values())).astype(float)
    for train, test in cv:
        tr, te = train[group] & keep, test[group] & keep
        if not te.any():
            continue
        for name, features in forms.items():
            x, y = scale(features, tr, te)
            out[name][te] = expit(y @ logits(x, target[tr], steps=14))
    assert all(np.isfinite(z[keep]).all() for z in out.values())
    return future, {k: dict(zip(future, v.T, strict=True)) for k, v in out.items()}, fresh, recent


def contrasts(rows, d, r, scope, kept, group, outcomes, baseline, kind):
    if min((kept & group).sum(), (kept & ~group).sum()) < 10:
        return
    g, levels = pd.factorize(d.series.iloc[r[kept]])
    n = len(levels)
    draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

    def mean(values, arm):
        weights = np.bincount(g, arm)
        totals = np.bincount(g, values * arm)
        mass = draws @ weights
        return totals.sum() / weights.sum(), (draws @ totals) / np.where(mass > 0, mass, np.nan)

    for key, value in outcomes.items():
        for model in ("raw", "residual"):
            target = value[kept].astype(float)
            if model == "residual":
                target -= baseline[key][kept]
            a, draw_a = mean(target, group[kept])
            b, draw_b = mean(target, ~group[kept])
            low, high = np.nanquantile(draw_a - draw_b, [0.025, 0.975])
            rows.append(
                dict(
                    kind=kind,
                    scope=scope,
                    model=model,
                    target=key,
                    n=(kept & group).sum(),
                    comparison=(kept & ~group).sum(),
                    observed=a,
                    base=b,
                    gain=a - b,
                    low=low,
                    high=high,
                    series=n,
                )
            )


def compare(rows, d, r, scope, use, target, pairs, y, p, split, kind):
    ci = bootstrap(d, r[use])
    for model, ref in pairs:
        pred = p[model][target][use]
        old = p[ref][target][use]
        outcome = y[target][use]
        loss = (pred - outcome) ** 2
        base = (old - outcome) ** 2
        rows.append(
            dict(
                kind=kind,
                scope=scope,
                split=split,
                model=model,
                ref=ref,
                target=target,
                n=use.sum(),
                rounds=len(np.unique(r[use])),
                pred=pred.mean(),
                observed=outcome.mean(),
                score=loss.mean(),
                base=base.mean(),
                **ci(base - loss),
            )
        )


def assess(rows, d, q, m, y, truth, p, out, land, split):
    u = m["u"]
    r = q["r"]
    a = r[u]
    fresh = m["fresh"]
    masks = dict(
        all=u >= 0,
        fresh=fresh,
        recent=~fresh,
        fresh_first=fresh & m["first"],
        fresh_on=fresh & m["on"],
        fresh_off=fresh & ~m["on"],
        fresh16=m["back"] >= 16,
        fresh64=m["back"] >= 64,
        fresh_multi=fresh & m["multi"],
        fresh_other=fresh & ~m["injured"],
        fresh_new=fresh & m["on"] & ~m["earlier"],
    )
    pairs = [
        ("history", "mate"),
        ("match", "history"),
        ("match", "wrong"),
        ("match", "rotated"),
        ("match", "stale"),
        ("audio", "match"),
        ("audio", "old"),
        ("audio", "gun"),
        ("audio", "step"),
        ("audio", "history"),
        ("gun", "history"),
        ("gun", "match"),
        ("stage", "audio"),
        ("separate", "audio"),
    ]
    for scope, mask in masks.items():
        full = scope in ("all", "fresh", "recent")
        if not full and split != "strict":
            continue
        for key in ("assist", "fire", "opening", "early", "trade", "any_damage", "other"):
            if key != "assist" and (not full or (key != "fire" and split != "strict")):
                continue
            tests = (
                pairs if key == "assist" and full else [("match", "history"), ("audio", "match"), ("audio", "history")]
            )
            compare(rows, d, a, scope, mask, key, tests, y, p, split, "actor_score")
    for key in ("assist", "fresh", "recent"):
        compare(
            rows,
            d,
            r,
            "all",
            r >= 0,
            key,
            [
                ("actor", "direct"),
                ("actor", "gated"),
                ("stage", "gated"),
                ("stage", "direct"),
                ("stage", "actor"),
                ("actor", "adamite"),
                ("stage", "adamite"),
                ("separate", "actor"),
            ],
            truth,
            out,
            split,
            "episode_score",
        )
    for key in ("safe", "win"):
        compare(rows, d, r, "all", r >= 0, key, [("mixed", "direct")], truth, out, split, "episode_score")
    future, post, new_fire, old_fire = land
    keep = q["landmark"]
    for key in future:
        compare(
            rows,
            d,
            r,
            "alive",
            keep,
            key,
            [("updated", "initial"), ("fire", "updated"), ("damage", "fire")],
            future,
            post,
            split,
            "landmark_score",
        )
    if split == "strict":
        for scope, status in (("fresh", fresh), ("recent", ~fresh)):
            contrasts(
                rows,
                d,
                a,
                scope,
                status & m["on"],
                m["matched"],
                {k: y[k] for k in ("assist", "fire", "opening", "trade", "any_damage", "other")},
                p["history"],
                "contrast",
            )
            contrasts(
                rows,
                d,
                a,
                scope + "_first",
                status & m["on"] & m["first"],
                m["matched"],
                {k: y[k] for k in ("assist", "fire", "any_damage", "other")},
                p["history"],
                "contrast",
            )
        for key, fired in (("fresh", new_fire), ("recent", old_fire)):
            early = truth[key + "_early"]
            contrasts(rows, d, r, key + "_damage", keep & fired, early, future, post["fire"], "landmark")
            contrasts(rows, d, r, key + "_fire", keep, fired, future, post["updated"], "landmark")
    for key, idx in (("fresh", fresh), ("recent", ~fresh)):
        print(
            split,
            key,
            idx.sum(),
            y["assist"][idx].sum(),
            {name: round(float(((pred["assist"][idx] - y["assist"][idx]) ** 2).mean()), 6) for name, pred in p.items()},
            flush=True,
        )


def calls(rows, d, q, m, y, p):
    u = m["u"]
    r = q["r"][u]
    for scope, group in (("fresh", m["fresh"]), ("recent", ~m["fresh"])):
        for key in ("history", "match", "audio", "stage"):
            prob = p[key]["assist"]
            for cut in (0.1, 0.2, 0.35):
                ids = first(r, q["now"][u], prob, group & (prob >= cut))
                if not len(ids):
                    continue
                hit = ids[y["assist"][ids]]
                rows.append(
                    dict(
                        kind="call",
                        scope=scope,
                        model=key,
                        cut=cut,
                        n=len(ids),
                        hits=len(hit),
                        miss=len(ids) - len(hit),
                        rounds=len(np.unique(r[group])),
                        observed=len(hit) / len(ids),
                        pred=prob[ids].mean(),
                        lead=np.median(m["hit"][hit]) / 64 if len(hit) else np.nan,
                        no_shot=(~y["fire"][ids]).sum(),
                        opening=y["opening"][ids].sum(),
                    )
                )
                if key != "audio" or cut != 0.2:
                    continue
                for tag, flag in (("hit", y["assist"]), ("miss", y["fire"] & ~y["assist"])):
                    sub = ids[flag[ids] & m["matched"][ids]]
                    if not len(sub):
                        continue
                    h = sub[prob[sub].argmax()]
                    z = u[h]
                    game = d.iloc[r[h]]
                    print(
                        "replay",
                        scope,
                        tag,
                        game.pair,
                        game["map"],
                        game["round"],
                        q["now"][z],
                        "CT" if m["j"][h] >= 5 else "T",
                        "focal",
                        q["j"][z] % 5 + 1,
                        "ally",
                        m["j"][h] % 5 + 1,
                        "pred",
                        round(float(prob[h]), 3),
                        "back",
                        m["back"][h],
                        "shot",
                        m["shot"][h],
                        "hit",
                        m["hit"][h],
                        "survive",
                        int(q["focal_alive"][z] > 40),
                        "win",
                        int(q["won"][z]),
                        flush=True,
                    )


def main():
    d, rows, q, m, y, x, direct = assemble()
    truth = episodes(q, m, y)
    stats(rows, q, m, y, truth)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p, out = refit(q, m, y, x, direct, truth, group, cv)
        post = landmark_models(q, m, truth, direct, group, cv)
        assess(rows, d, q, m, y, truth, p, out, post, split)
        if split == "strict":
            calls(rows, d, q, m, y, p)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
