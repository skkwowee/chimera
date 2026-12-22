"""Crocidolite. How much movement away from the shooter was already present?

Development only. Extend Lepidocrocite Relay at the same Aragonite
preplant wound +2s readings. Reuse underlying team/event/map, team/event
and map exclusion refits. Hundreds of correlated roles, angles, timings
and weights were screened on these labels. Paired series resampling at
fixed forecasts omits selection and refit uncertainty. First means one
earliest eligible clock per round, Equal gives rounds unit total weight
and Omit drops one map from strict scores. Clocks can overlap.

Decompose Relay's Back term for each included injury of a player alive
at the pause. Project the victim's horizontal velocity onto the axis
pointing away from the shooter. Freeze that axis at the last 16-tick
grid pose strictly before the wound. Compare the 16 ticks ending then
with the 16 beginning at the next grid pose. Normalize by 220 units/s
and cap speed at 1.2 as in Relay. For positive outward components B
before and A after, Carry is min(A,B) and New is A minus Carry. Variants
of Back retain the original site weight and all other Relay terms.
Swapped uses a living teammate's displacement on the original axis.
Rotated uses another opposing slot where available.

Geometry rows count injury readings above each post threshold.
Persist is the fraction also over that threshold before. Prior is
summed Carry divided by summed A. Near_prior weights both by the
site weight. Began is the share of A from zero prior outward motion.
Unique uses the first eligible reading per round, victim and injury tick.
Fresh also requires a single source and no gun wound of the victim in
the prior 32 ticks. Repeat requires another in that period. Isolate
excludes a further gun hit within 16 ticks too. Round uses one first
injury per round. Wrong and Line substitute a teammate's contemporary
motion or a different shooter bearing for the earlier comparator.

Exact matches a second injury-centered grid by round, tick, source and
victim. Require at least 32 ticks observed since injury. Use one first
eligible observation per distinct injury for these descriptive ratios.
Fix bearing at tick -16. Symmetric compares [-32,-16] to [16,32].
Short uses [-16,-8] and [8,16]. Instant compares [-32,-16] to [0,16].
Tight uses [-16,-1] and [0,16], adjusting for duration. Future poses
beyond the pause never enter any estimate.

Flank adds three corrections to Relay in T minus CT log odds per
surviving victim. Let c be pre-injury yaw cosine toward the shooter and
w the Hausmannite site weight. For fresh injuries subtract 1.3 w times
max(-c,0). When c is at most .7, subtract 1.2 times post speed times
half of one minus pre/post movement cosine. Treat a stationary vector
as cosine zero. Otherwise add .9 w when the active weapon ammo field
at post end is below three. Zero can include a different item.
This empirical adjustment does not imply running low is advantageous.
Wrong controls cycle the corresponding input among living teammates.

Win subsets include a clock if it contains a qualifying injury.
Advantage tilts Braunite First five-second count probabilities by
exp(increment times sign of CT minus T losses). Mortality subtracts
slot contributions from held five-second death log odds. Both use
summed Brier. Shift takes the first crossing per round and threshold
oriented toward the gaining side. Lead counts the first unique opposing
gun kill in two seconds where present. Trade requires a return within
1.5 seconds. Later outcomes serve only as labels. Set BRAUNITE_CACHE
to the local forecasts. These spectator cues cannot distinguish a
voluntary retreat from game physics or establish perception or cause.
"""

import time

import numpy as np
import pandas as pd
from lepidocrocitevalue16 import (
    BITS,
    IDS,
    OUT,
    PRIOR,
    SIGN,
    STAGE,
    assess,
    bank,
    build,
    courses,
    development,
    equal,
    events,
    frames,
    gather,
    labels,
    lanes,
    moments,
    moves,
    norm,
    perturb,
    reserves,
    rotate,
    sample,
    signals,
    unit,
    window,
)
from tidetail16 import intervals

FILE = OUT / "crocidolitevalue.csv"


def retreat(z, entries):
    ri, si, vi, ti, valid, activity, curve, yaw_score, recoil, tap = entries
    b = np.flatnonzero(valid & z["live"][ri, vi])
    r, j, v, dt = ri[b], si[b], vi[b], ti[b]
    h = dt // 16
    a = np.arange(len(r))
    lead = np.stack([h + 2, h + 1, h, h - 1, h * 0], 1) * 16
    x = frames(z, r, lead[:, [4, 0, 1, 2, 3]])[:, [1, 2, 3, 4, 0]]
    assert (
        (lead[:, 0] - lead[:, 1] == 16) & (lead[:, 2] - lead[:, 3] == 16) & (lead[:, 1] > dt) & (lead[:, 2] <= dt)
    ).all()
    victim = x[a, :, v]
    source = x[a, :, j]
    o0, o1, o2, o3, now = victim[:, :, :2].transpose(1, 0, 2)
    bearing = unit(o1 - source[:, 1, :2])

    def dot(a, b):
        return (a * b).sum(1)

    def comp(v, u=bearing):
        return dot(unit(v), u) * (norm(v) / 55).clip(0, 1.2)

    def yaw(k):
        angle = np.deg2rad(victim[:, k, 3])
        return np.stack([np.cos(angle), np.sin(angle)], 1)

    pre = o1 - o0
    post = o3 - o2
    start = comp(pre)
    end = comp(post)
    late = comp((now - o2) / h[:, None])
    speed = norm(pre) / 55
    pace = norm(post) / 55
    before = start.clip(0)
    after = end.clip(0)
    old = dot(yaw(1), -bearing)
    aim = dot(yaw(3), -bearing)
    _, _, dist, p = reserves(z)
    near = (np.exp(-dist / 1100) * abs(2 * p - 1)[:, None])[r, v]
    shift = 1.5 * near * after
    np.testing.assert_allclose(-shift, recoil[b, v], atol=1.0e-7)
    tick = z["tick"][r] - dt
    with np.load(OUT / "popfire-local.npz") as f:
        rows, e = window(f["events"], z["r"][r], tick - 65, 81)
    age = tick[rows] - e[:, 1]

    def count(flag):
        return np.bincount(rows[flag], minlength=len(r))

    wound = (
        (e[:, 2] >= 0)
        & (e[:, 3] == v[rows])
        & (e[:, 2] // 5 != e[:, 3] // 5)
        & (e[:, 4] == 1)
        & (e[:, 5] == 0)
        & (e[:, 6] > 0)
    )
    tied = count(wound & (age == 0)) > 1
    previous = count(wound & (age > 0) & (age <= 32)) > 0
    fresh = ~tied & ~previous
    repeated = count(wound & (age < 0)) > 0
    shots = (e[:, 2] == v[rows]) & (e[:, 4] == 1) & (e[:, 5] == 2)
    fired = count(shots & (age > 0) & (age <= 16)) > 0
    response = count(shots & (age < 0)) > 0
    assert (age >= -16).all() and (e[:, 1] <= z["tick"][r[rows]]).all()
    alive = z["live"][r, j]
    started = (after - before).clip(0)
    underway = np.minimum(before, after)
    signed = SIGN[v]

    def aggregate(w):
        return np.bincount(r, weights=w * signed, minlength=len(z["r"]))

    matched, p0, p1, p2, p3, p4, p5 = exact(z, r, j, v, dt)
    assert (matched <= fresh).all()
    ids = np.column_stack([z["r"][r], v, tick])

    def distinct(mask):
        t = np.flatnonzero(mask)
        unique = np.zeros(len(mask), bool)
        unique[t[np.unique(ids[t], axis=0, return_index=True)[1]]] = True
        return unique

    all_hits = np.ones(len(v), bool)
    first = distinct(all_hits)
    peer = rotate(z["live"][r])
    wrong = peer[a, v]
    wrong_move = comp(x[a, 3, wrong, :2] - x[a, 2, wrong, :2]).clip(0)
    shooter = peer[a, j]
    axis = unit(o1 - x[a, 1, shooter, :2])
    wrong_line = comp(post, axis).clip(0)
    split = 1.5 * near
    raw = dict(
        drop=0.0,
        before=before,
        carry=underway,
        new=started,
        launch=after * (before == 0),
        faster=after * (before > 0),
        swapped=wrong_move,
        rotated=wrong_line,
        late=late.clip(0),
        scale=0.5 * after,
        boost=1.5 * after,
        facing=after * (old > 0.7),
        side=after * (old <= 0.7),
        fresh=after * fresh,
        first=after * first,
        front=(-end).clip(0),
        total=(pace * 0.25).clip(0, 1.2),
    )
    vals = {k: aggregate(shift - split * w) for k, w in raw.items()}
    for key, w in dict(early=p0, near=p1, now=p2, later=p3).items():
        vals["exact_" + key] = aggregate(matched * (shift - split * w.clip(0)))
    vals["exact_null"] = aggregate(matched * shift)
    # Additional actor-state terms.
    front = old > 0.7

    def factors(angle, change, motion, ammo, basis):
        aligned = angle > 0.7
        arc = basis * (-angle).clip(0) * fresh
        corner = 0.5 * (1 - dot(unit(change), unit(motion))).clip(0, 2)
        pivot = corner * (norm(motion) / 55).clip(0, 1.2) * ~aligned
        short = basis * aligned * (ammo < 3)
        return -1.3 * arc, -1.2 * pivot, 0.9 * short

    mag = victim[:, 3, 8]
    rear, pivot, ammo = factors(old, pre, post, mag, near)
    risk = rear + pivot
    flank = risk + ammo

    def put(k, t):
        vals[k] = aggregate(t)

    put("flank", flank)
    for key, w in dict(rear=rear, pivot=pivot, ammo=ammo, pressure=risk).items():
        put("only_" + key, w)
        put("omit_" + key, flank - w)
    put("underway", flank + shift - split * underway)
    put("emerging", flank + shift - split * started)
    put("first_flank", flank * first)
    put("mild", 0.5 * flank)
    put("strong", 1.5 * flank)
    put("reverse", -flank)
    put("front_more", flank - 0.75 * near * after)
    put("follow", flank * (dt < 128))
    put("anchor", flank * (dt == 128))
    put("shooter_alive", flank * alive)
    put("shooter_dead", flank * ~alive)
    put("sprint", flank - pivot * (speed < 0.1))
    put("wrong_source", sum(factors(dot(yaw(1), -axis), pre, post, mag, near)))
    put(
        "wrong_move",
        sum(factors(old, x[a, 1, wrong, :2] - x[a, 0, wrong, :2], x[a, 3, wrong, :2] - x[a, 2, wrong, :2], mag, near)),
    )
    put(
        "wrong_yaw",
        sum(
            factors(
                dot(
                    unit(np.stack([np.cos(np.deg2rad(x[a, 1, wrong, 3])), np.sin(np.deg2rad(x[a, 1, wrong, 3]))], 1)),
                    -bearing,
                ),
                pre,
                post,
                mag,
                near,
            )
        ),
    )
    put("after_yaw", sum(factors(aim, pre, post, mag, near)))
    put("before_yaw", sum(factors(dot(yaw(0), -bearing), pre, post, mag, near)))
    alt = (1 - p[:, None]) * z["dist"][:, 0, 0] + p[:, None] * z["dist"][:, 0, 1]
    far = (np.exp(-alt / 1100) * abs(2 * p - 1)[:, None])[r, v]
    put("wrong_site", sum(factors(old, pre, post, mag, far)))
    for key, w in dict(
        before=victim[:, 1, 8], origin=victim[:, 2, 8], late=victim[:, 4, 8], rotated=x[a, 3, wrong, 8]
    ).items():
        put("ammo_" + key, risk + 0.9 * near * front * (w < 3))
    for key, w in dict(
        zero=mag == 0,
        nonzero=mag > 0,
        active=response,
        idle=~response,
        lost=~alive,
        alive=alive,
        changed=mag != victim[:, 1, 8],
        low=victim[:, 1, 8] < 3,
        armed=z["kit"][r, v, 12] >= 4,
    ).items():
        put("keep_" + key, risk + ammo * w)

    def any_row(mask):
        return np.bincount(r, weights=mask, minlength=len(z["r"])) > 0

    first_round = np.zeros(len(r), bool)
    order = np.lexsort((tick, r))
    first_round[order[np.unique(z["r"][r[order]], return_index=True)[1]]] = True
    event = dict(
        all=all_hits,
        unique=first,
        fresh=first & fresh,
        repeat=first & previous,
        isolate=first & fresh & ~repeated,
        round=first_round,
        trigger=dt == 128,
        follow=dt < 128,
        front=first & front,
        side=first & ~front,
        fired=first & fired,
        quiet=first & ~fired,
        swap=first & (wrong != v),
        source=first & (shooter != j),
    )
    slots = dict(
        victim=any_row(all_hits),
        unique=any_row(first),
        fresh=any_row(fresh),
        repeat=any_row(previous),
        alone=any_row(fresh) & ~any_row(previous),
        follow=any_row(dt < 128),
        exact=any_row(matched),
        wrong=any_row(wrong != v),
        rear=any_row(old < 0),
        low=any_row(ammo > 0),
        back=any_row(after > 0.1),
    )
    d = dict(
        r=r,
        j=j,
        v=v,
        dt=dt,
        start=start,
        end=end,
        near=near,
        old=old,
        mag=mag,
        front=front,
        underway=underway,
        started=started,
        turn=pivot,
        arc=rear,
        short=ammo,
        fresh=fresh,
        matched=matched,
        first=distinct(matched),
        p0=p0,
        p1=p1,
        p2=p2,
        p3=p3,
        p4=p4,
        p5=p5,
        wrong=wrong_move,
        line=wrong_line,
    )
    print("counts", len(r), first.sum(), fresh.sum(), matched.sum(), (after > 0.1).sum())
    print("low", int((ammo > 0).sum()), "zero", int(((ammo > 0) & (mag == 0)).sum()))
    return vals, d, event, slots


def exact(z, r, j, v, dt):
    clock = z["tick"][r] - dt
    key = (z["r"][r] * 10**7 + clock) * 10 + v
    with np.load(OUT / "refugegrid-local.npz") as f:
        lookup = (f["r"] * 10**7 + f["tick"]) * 10 + f["j"]
        assert np.all(np.diff(lookup) > 0)
        ix = np.searchsorted(lookup, key).clip(max=len(lookup) - 1)
        use = (lookup[ix] == key) & (f["i"][ix] == j) & (dt >= 32)
        a = np.flatnonzero(use)
        assert (clock[a] + 32 <= z["tick"][r[a]]).all()
        off = f["off"]
        desired = np.array([-32, -16, -1, 0, 16, 32, -8, 8])
        take = np.searchsorted(off, desired)
        np.testing.assert_array_equal(off[take], desired)
        x = f["x"][ix[a, None], take]
    b = np.arange(len(a))
    pos = x[b, :, v[a]]
    rival = x[b, 1, j[a]]
    m = ((pos[:, :, 5] > 0).all(1)) & (rival[:, 5] > 0)
    axis = unit(pos[:, 1, :2] - rival[:, :2])

    def comp(end, start):
        d = pos[:, end, :2] - pos[:, start, :2]
        limit = 55 * (desired[end] - desired[start]) / 16
        out = np.zeros(len(r))
        out[a] = (axis * unit(d)).sum(1) * (norm(d) / limit).clip(0, 1.2)
        return out

    use[a] = m
    return use, comp(1, 0), comp(2, 1), comp(4, 3), comp(5, 4), comp(6, 1), comp(4, 7)


def decomposition(rows, z, frame, d, tag, pre, post, mask, threshold=0.1):
    r = d["r"]
    near = d["near"]
    b = np.maximum(0, pre)
    y = np.maximum(0, post)
    keeps = mask & (y > threshold)
    n = keeps.sum()
    if n < 10:
        return
    ratios = dict(
        persist=(np.ones_like(b), b > threshold),
        prior=(y, np.minimum(b, y) / y.clip(1e-10)),
        began=(y, b <= 0),
        near_prior=(y * near, np.minimum(b, y) / y.clip(1e-10)),
    )
    for k, (weight, stat) in ratios.items():
        w = weight[keeps]
        if w.sum() == 0:
            continue
        ix = r[keeps]
        value = np.average(stat[keeps], weights=w)
        band = intervals(frame.iloc[ix], w, stat[keeps, None])
        rows.append(
            dict(
                split="geometry",
                scope=tag,
                task="retreat",
                n=n,
                model=k,
                cut=threshold,
                population=int(mask.sum()),
                score=value,
                rounds=len(np.unique(z["r"][ix])),
                pre_mean=pre[keeps].mean(),
                post_mean=post[keeps].mean(),
                already=(b[keeps] > threshold).sum(),
                series_low=band["series_low"][0],
                series_high=band["series_high"][0],
                series_n=band["series_n"][0],
            )
        )


def report(rows, z, frame, d, groups):
    for name, mask in groups.items():
        for cut in (0, 0.1, 0.25):
            decomposition(rows, z, frame, d, name, d["start"], d["end"], mask, cut)
    for key in ("wrong", "line"):
        mask = groups["swap" if key == "wrong" else "source"]
        decomposition(rows, z, frame, d, key, d[key], d["end"], mask)
    for name, x, y in [
        ("symmetric", "p0", "p3"),
        ("instant", "p0", "p2"),
        ("tight", "p1", "p2"),
        ("short", "p4", "p5"),
    ]:
        for cut in (0, 0.1, 0.25):
            decomposition(rows, z, frame, d, name, d[x], d[y], d["first"], cut)


def advantage(rows, z, frame, s, idx, vals, d):
    raw = gather(STAGE, z, s)["first"]
    q = raw[:, :36]
    count = np.arange(36)
    direction = np.sign(count % 6 - count // 6)
    column = np.eye(3)[1 + direction]
    pred = {"original": q @ column}
    for name in ("flank", "only_pressure", "only_ammo", "mild", "reverse"):
        tilt = q * np.exp(vals[name][:, None] * direction)
        tilt /= tilt.sum(1, keepdims=True)
        pred[name] = tilt @ column
    assess(rows, z, frame, s, "advantage", column[IDS[idx]], pred, ["flank"])
    base = raw[:, 36:46]
    death = dict(original=base)
    for k, v in dict(flank=d["turn"] + d["arc"] + d["short"], pressure=d["turn"] + d["arc"], ammo=d["short"]).items():
        f = np.zeros_like(z["live"], float)
        np.add.at(f, (d["r"], d["v"]), v)
        death[k] = base / (base + (1 - base) * np.exp(f))
    assess(rows, z, frame, s, "mortality", BITS[idx], death, ["flank"])
    return pred["original"]


def examples(rows, z, frame, pred, data, idx, law):
    old = pred["relay"]
    q = pred["flank"]
    r = data["r"]
    y = z["win"]
    adv = np.sign(IDS[idx] % 6 - IDS[idx] // 6)
    turned = (q >= 0.5) != (old >= 0.5)
    for task, cut in [("win", x) for x in (0.01, 0.025, 0.05, 0.075)] + [
        ("switch", 0.0),
        ("switch", 0.05),
        ("favorite", 0.025),
    ]:
        pick = abs(q - old) >= cut
        if task == "switch":
            pick &= turned
        if task == "favorite":
            pick &= (q > 0.5) == (q > old)
        keep = np.flatnonzero(pick)
        ix = keep[np.unique(z["r"][keep], return_index=True)[1]]
        if not len(ix):
            continue
        up = q[ix] > old[ix]
        hit = up == y[ix]
        price = np.where(up, q[ix], 1 - q[ix])
        prior = np.where(up, old[ix], 1 - old[ix])
        good = adv[ix] * np.where(up, 1, -1)
        lag = z["kill_lag"][ix]
        lead = lag <= 128
        rows.append(
            dict(
                split="strict",
                scope="shift",
                task=task,
                model="flank",
                ref="relay",
                cut=cut,
                n=len(ix),
                rounds=len(np.unique(z["r"])),
                hits=hit.sum(),
                miss=(~hit).sum(),
                next_kill=lead.sum(),
                traded=z["trade"][ix].sum(),
                lead_median=np.median(lag[lead]) / 64 if lead.any() else None,
                forecast=price.mean(),
                prior=prior.mean(),
                observed=hit.mean(),
                gain=((prior - hit) ** 2 - (price - hit) ** 2).mean(),
                ahead=(good > 0).sum(),
                behind=(good < 0).sum(),
                expected_ahead=law[ix, np.where(up, 2, 0)].sum(),
                expected_behind=law[ix, np.where(up, 0, 2)].sum(),
            )
        )
        if cut != 0.025 or task != "win":
            continue
        for yes in [True, False]:
            for lead in [True, False]:
                ids = ix[(hit == yes) & (up == lead) & (np.bincount(r, minlength=len(y))[ix] == 1)]
                if not len(ids):
                    continue
                u = ids[np.argmax(abs(q[ids] - old[ids]))]
                a = frame.iloc[u]
                print(
                    "case",
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][u],
                    "Relay",
                    old[u],
                    "Flank",
                    q[u],
                    "T win",
                    y[u],
                    "live",
                    np.flatnonzero(z["live"][u]),
                    "next",
                    z["src"][u],
                    z["dst"][u],
                    z["kill_lag"][u],
                    z["trade"][u],
                )
                for b in np.flatnonzero(r == u):
                    print(
                        {
                            k: round(float(data[k][b]), 3)
                            for k in (
                                "j",
                                "v",
                                "dt",
                                "start",
                                "end",
                                "near",
                                "old",
                                "mag",
                                "turn",
                                "arc",
                                "short",
                                "fresh",
                            )
                        }
                    )


def main():
    start = time.monotonic()
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    old, _, trace, missing = build(z)
    mesh = bank(z, frame)
    details = lanes(z, mesh)
    opts, _ = signals(z, mesh, details)
    y = z["win"]
    reset, masks, data, _ = moments(z, trace, missing)
    prev, _, details = courses(z, data)
    brace, info = moves(z, frame, data, details)
    relay, _, extra, entries = events(z)
    vals, d, groups, slots = retreat(z, entries)
    rows = []
    report(rows, z, frame, d, groups)
    idx, _ = labels(z)
    slots.update(episode=masks["episode"], new_hit=extra["new_hit"], repeat_only=extra["repeated_only"])
    valid = entries[4]
    print("features", round(time.monotonic() - start, 1), len(vals), valid.mean())
    for s in ("strict", "teams", "maps"):
        pair = gather(PRIOR, z, s)["pair"]
        guard = perturb(pair, opts["guard"])
        split = perturb(guard, old["split"])
        prior = perturb(split, reset["reset"])
        course = perturb(prior, prev["course"])
        prior_brace = perturb(course, brace["brace"])
        base = perturb(prior_brace, relay["relay"])
        if s == "strict":
            np.testing.assert_allclose(np.mean((y - base) ** 2), 0.1243907526, atol=1e-9, rtol=0)
        pred = {k: perturb(base, w) for k, w in vals.items()}
        pred.update(relay=base, brace=prior_brace, no_back=perturb(base, vals["flank"] + vals["drop"]))
        np.testing.assert_allclose(pred["drop"], perturb(prior_brace, relay["drop_back"]), atol=2e-7)
        np.testing.assert_allclose(pred["before"], perturb(prior_brace, relay["step_before"]), atol=2e-7)
        assess(rows, z, frame, s, "win", y, pred, ["flank"])
        equal(rows, z, frame, s, pred, "flank")
        comparison = {
            k: pred[k]
            for k in (
                "drop",
                "before",
                "carry",
                "new",
                "launch",
                "swapped",
                "rotated",
                "late",
                "relay",
                "front",
                "facing",
                "side",
            )
        }
        assess(rows, z, frame, s, "compare", y, comparison, ["relay", "carry", "new"])
        exactmask = slots["exact"]
        ex = {
            k: pred[k][exactmask]
            for k in ("exact_early", "exact_near", "exact_now", "exact_later", "exact_null", "relay")
        }
        assess(
            rows,
            dict(r=z["r"][exactmask]),
            frame.iloc[exactmask],
            s,
            "aligned",
            y[exactmask],
            ex,
            ["exact_now", "exact_later"],
        )
        for task, mask in slots.items():
            keys = [
                "flank",
                "relay",
                "new",
                "carry",
                "before",
                "drop",
                "wrong_move",
                "wrong_source",
                "only_pressure",
                "only_ammo",
                "ammo_before",
                "keep_nonzero",
            ]
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                task,
                y[mask],
                {k: pred[k][mask] for k in keys},
                ["flank"],
            )
        if s == "strict":
            for name in sorted(frame["map"].unique()):
                m = frame["map"].to_numpy() != name
                assess(
                    rows,
                    dict(r=z["r"][m]),
                    frame.iloc[m],
                    s,
                    "omit_" + name,
                    y[m],
                    {k: pred[k][m] for k in ["relay", "flank"]},
                    ["flank"],
                )
        law = advantage(rows, z, frame, s, idx, vals, d)
        if s == "strict":
            examples(rows, z, frame, pred, d, idx, law)
        print(
            s, round(time.monotonic() - start, 1), {k: round(float(((p - y) ** 2).mean()), 7) for k, p in pred.items()}
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
