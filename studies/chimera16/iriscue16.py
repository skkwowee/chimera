"""Iris. Can two survivors hurt the same killer from different angles?

Development only. At each Camellia opposing gun death, keep the round
if still active with the killer and at least two victim teammates alive.
Collapse simultaneous deaths attributed to the same killer. Do not filter
on future duration, combat or team response. Overlap in a round remains.

Primary: strict Brier on TWO, at least two different survivors dealing
new opposing firearm HP damage to the killer on ticks +1..128. Exact
ties count for this target only as multiple sources, with no inferred
order. Compare Cross to Activity. Both use resource, spacing, timing,
readiness, current reciprocal vision, aim, historical shots and damage,
and Dahlia navigation opportunities to engage. Take the best and runner
up on each channel. Cross adds sight and activity for the same pair,
the angle between helpers measured in 3D at the killer, and the need for
the killer to switch aim. Sight is a nominal field with wall, smoke,
scope and flash approximations. Inferring intent, actual perception or
causal impact from these fields is not justified.

Near uses resources and proximity. Eyes adds vision and movement-based
route openings. Activity also adds gunfire, steps and gun HP history.
Ready uses a positive active clip, no reload and no flash as a proxy.
Flat adds paired terms with angles flattened. Old replaces the extra
terms with poses and sight 16 ticks before the death and a correspondingly
earlier 32-tick event window. Wrong cycles the bearing vectors through
living teammates, which cannot change the separation of a two-player pair.
Swap rotates current emitted and hit history among living teammates for
the interaction terms only. Ordinary controls remain fixed. Two_lines
requires two nominal helper views. Split means at least one such pair
at least 30 degrees apart, close means two lines but no wide pair.

Trade requires any living teammate to kill the killer by +128. Finish
requires a unique initial helper dealing new damage then a DIFFERENT
one killing the killer on a later tick within the horizon. This includes
a third trader. Ordered excludes simultaneous first sources. At the first
new nonlethal hit, Update clocks require a unique first helper and at
least one other living teammate with the killer alive and horizon open.
These forecasts use only observations then available and retain the
original deadline. Shots and casualties are exact through the update.
The freshest poses are sampled on the preceding eight-tick grid, up to
seven ticks old. Dead players are never eligible for subsequent responses.
Bare vs Pose and Frozen vs Activity isolate refreshed geometry at the
same hit clock, without and with additional helper discharge and damage
terms respectively. Stale uses original geometry and helper cues. All
five share the current clock, injury, and first-attacker information.

Pair is a separate event clock. In 8-tick increments from the kill
through +64, activate on first simultaneous sight with the round still
active. Merge duplicate activations on the same killer at the same
tick, retaining the earliest origin. Fix exactly the two best-aligned
viewers at that tick, ties to lower slot. Measure only subsequent gun
damage and kills by this pair through +128 from origin. Pair Two requires
both players to hit, Pair Trade requires either to kill, Finish requires
a unique first damaging player and the other player killing on a later
tick. Dual means both discharged
guns in the preceding 32 ticks. Earlier means either previously hit this
killer in those ticks. Pair summary lead is seconds elapsed to activation.
Pair models use current range, health and clock, then aim and return
sight, then prior fire and damage, then angular separation and 30-degree
indicator. In Angle rows gain means wide minus narrow rate. Residual
subtracts held Activity forecasts from actual trade before comparing.
Additional cutoffs of 20 and 45 degrees are exploratory sensitivity checks.
Do not infer a lasting crossfire between these samples.

Scores use training-only scaling and logistic ridge 100. Strict excludes
both teams, event and map. Refits overlap. All but the strict primary
are exploratory. Gain is reduced Brier. Intervals resample whole series
with forecasts fixed. Alerts select first threshold crossing per round
with ties by forecast then killer slot. Lead in seconds is among hits.
"""

import numpy as np
import pandas as pd
from dahliacue16 import OUT, samples
from dahliagrid16 import OFF, grid
from quincecue16 import odds
from salalbank16 import geometry
from teakcue16 import stats


def data():
    z = samples()
    live = z["active"] & (z["ok"].sum(1) >= 2)
    choices = np.flatnonzero(live)
    _, ix = np.unique(z["kills"][choices, :3], axis=0, return_index=True)
    h = choices[ix]
    z["grid"] = grid(z)
    with np.load(OUT / "dahliabank-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        z["paths"] = f["routes"]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    r = z["r"][h]
    l, f = np.searchsorted(ev[:, 0], [r, r + 1])
    count = f - l
    ix = np.repeat(np.arange(len(h)), count)
    row = np.arange(len(ix)) + np.repeat(l - (np.cumsum(count) - count), count)
    dt = ev[row, 1] - z["tick"][h[ix]]
    good = (dt > -48) & (dt <= 128)
    dt = dt[good]
    ix = ix[good]
    i, j, gun, kind, amt = ev[row[good], 2:].T
    lost = (kind == 1) & (j >= 0)
    hurt = (kind == 0) & (gun == 1) & (amt > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    kill = (kind == 1) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    step = (kind == 3) & (i >= 0)
    shooter = z["i"][h]
    mates = z["ok"][h]
    directed = (j == shooter[ix]) & mates[ix, i]
    incoming = (i == shooter[ix]) & mates[ix, j]

    def first(ok, slot):
        w = ok & (dt > 0)
        target = np.full((len(h), 10), 999)
        np.minimum.at(target, (ix[w], slot[w]), dt[w])
        return target

    when = first(hurt & directed, i)
    death = first(lost, j)
    trade = first(kill & directed, i)
    repeat = first(kill & incoming, j)
    order = np.sort(when, axis=1)
    a = when.argmin(1)
    first_tick = order[:, 0]
    second_tick = order[:, 1]
    unique = first_tick < second_tick
    trade_tick = trade.min(1)
    trader = trade.argmin(1)
    finish = unique & (trade_tick < 999) & (first_tick < trade_tick) & (trader != a)
    assert (when[trade < 999] <= trade[trade < 999]).all()
    assert not (finish & (second_tick == 999)).any()
    update = (
        (first_tick < 128)
        & unique
        & (death[np.arange(len(h)), shooter] > first_tick)
        & (z["remaining"][h] > first_tick)
    )
    at = np.where(update, first_tick, 0)
    active = mates & (death > at[:, None])
    other = active & (np.arange(10) != a[:, None])
    update &= other.any(1)
    at = np.where(update, first_tick, 0)

    def history(end):
        if np.ndim(end) == 0:
            end = np.full(len(h), end)
        age = end[ix] - dt
        band = (age >= 0) & (age < 32)
        out = np.zeros((len(h), 10, 8))
        for k, (test, slot) in enumerate(
            ((fire, i), (step, i), (hurt, i), (hurt, j), (hurt & directed, i), (hurt & incoming, j))
        ):
            w = band & test
            np.add.at(out[:, :, k], (ix[w], slot[w]), 1)
            if k in (0, 4):
                np.maximum.at(out[:, :, 6 + (k == 4)], (ix[w], slot[w]), (32 - age[w]) / 32)
        return out

    # Extra event context at the first observed hit, capped to the update.
    extra = np.zeros((len(h), 4))
    w = (dt > 0) & (dt <= at[ix])
    for col, test in enumerate((hurt & directed, hurt & incoming)):
        sel = w & test
        np.add.at(extra[:, col], ix[sel], amt[sel])
    extra[:, 2] = at
    extra[:, 3] = np.log(129 - at)
    target = dict(two=second_tick, trade=trade_tick, finish=np.where(finish, trade_tick, 999))
    t = dict(
        h=h,
        hero=shooter,
        mates=mates,
        at=at,
        a=a,
        first_tick=first_tick,
        other=other,
        update=update,
        events=history(0),
        past=history(-16),
        recent=history(at),
        extra=extra,
        death=death,
        when=when,
        trader=trader,
        unique=unique,
        repeat=repeat.min(1),
        target=target,
    )
    print(
        "events",
        len(h),
        {k: int((v < 999).sum()) for k, v in target.items()},
        "update",
        update.sum(),
        "other",
        (update & finish).sum(),
        flush=True,
    )
    return z, t


def unit(delta):
    return delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(min=1)


def top(m, *metrics):
    return np.concatenate([np.sort(np.where(m, v, 0), axis=1)[:, -2:] for v in metrics], 1)


def vectors(x, g, i, events):
    row = np.arange(len(x))
    to = g[row, :, i]
    back = g[row, i]
    pos = x[:, :, :3] - x[row, i, None, :3]
    ray = unit(pos)
    dist = np.linalg.norm(pos, axis=-1)
    return dict(
        v=to[:, :, 3],
        w=back[:, :, 3],
        u=to[:, :, 6],
        b=back[:, :, 6],
        wall=to[:, :, 1],
        smoke=to[:, :, 2],
        aim=to[:, :, 4],
        rev=back[:, :, 4],
        distance=dist,
        bearing=ray,
        ready=(x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0),
        signals=events,
    )


def rotate(arr, m):
    n = np.arange(len(m))[:, None]
    slots = np.arange(10)
    key = np.where(m, slots, 10)
    bank = np.sort(key, axis=1)
    rank = m.cumsum(1)
    peer = bank[n, rank % m.sum(1, keepdims=True)]
    return arr[n, peer]


def partners(v, m, travel, mode):
    seen, aim, back, ready, unitvec, signal = (v[k] for k in ("v", "u", "b", "ready", "bearing", "signals"))
    if mode == "wrong":
        unitvec = rotate(unitvec, m)
    if mode == "swap":
        signal = rotate(signal, m)
    ii, jj = np.triu_indices(10, 1)
    valid = m[:, ii] & m[:, jj]
    sine = np.linalg.norm(unitvec[:, ii] - unitvec[:, jj], axis=-1) * 0.5
    double = valid & (seen[:, ii] > 0) & (seen[:, jj] > 0)
    wide = double & (sine >= np.sin(np.deg2rad(15)))
    if mode == "flat":
        sine = np.ones_like(sine)

    def pair(weight):
        return np.minimum(weight[:, ii], weight[:, jj]) * valid

    def maximum(x):
        return np.max(x, axis=1)

    shoot = signal[:, :, 0] > 0
    live = seen * ready
    fired = aim * shoot
    joint = pair(live)
    activity = pair(shoot * live)
    turn = np.abs(back[:, ii] - back[:, jj])
    outside = np.abs(v["w"][:, ii] - v["w"][:, jj])
    score = np.c_[
        maximum(joint),
        maximum(activity),
        maximum(pair(fired)),
        maximum(pair(aim)),
        maximum(joint * turn),
        maximum(joint * outside),
        maximum(double * sine),
        maximum(joint * sine),
        maximum(pair(aim) * sine),
        maximum(pair(fired) * sine),
        maximum(activity * sine),
        maximum(pair(travel) * sine),
        maximum(pair(travel) * turn * sine),
    ]
    return score, dict(
        two_lines=double.any(1),
        split=wide.any(1),
        close=double.any(1) & ~wide.any(1),
        both_ready=joint.max(1) > 0,
        both_fired=activity.max(1) > 0,
    )


def base_features(z, t):
    h, e, m = t["h"], t["hero"], t["mates"]
    row = np.arange(len(h))
    x = z["x"][h, 1]
    k = x[row, e]
    signals = t["events"]
    v = vectors(x, z["geom"][h, 1], e, signals)
    old = vectors(z["x"][h, 0], z["geom"][h, 0], e, t["past"])
    motion = x[:, :, :3] - z["x"][h, 0, :, :3]
    speed = np.linalg.norm(motion, axis=-1).clip(max=80)
    advance = -(motion * v["bearing"]).sum(2).clip(-80, 80)
    near = np.c_[
        z["seconds"][h],
        e < 5,
        m.sum(1),
        (x[:, :, 5] > 0).sum(1),
        k[:, [5, 6, 7, 8, 9, 10, 11, 13, 14]],
        speed[row, e],
        top(m, np.exp(-v["distance"] / 450), x[:, :, 5], x[:, :, 7], speed, advance + 80, v["ready"]),
    ]
    path = z["paths"][h[:, None], 5 * np.arange(10) + e[:, None] % 5, 0]
    travel = path[:, :, 11]
    eyes = np.c_[
        near,
        (m * v["v"]).sum(1),
        (m * v["w"]).sum(1),
        top(
            m,
            v["u"],
            v["aim"],
            v["b"],
            v["rev"],
            v["wall"],
            v["smoke"],
            old["u"],
            old["b"],
            path[:, :, 1],
            path[:, :, 5],
            path[:, :, 7],
            travel,
        ),
    ]
    activity = np.c_[
        eyes,
        signals[row, e, :4],
        top(
            m,
            signals[:, :, 0],
            signals[:, :, 1],
            signals[:, :, 2],
            signals[:, :, 3],
            signals[:, :, 4],
            signals[:, :, 5],
            signals[:, :, 6],
            signals[:, :, 7],
        ),
    ]
    pair, flags = partners(v, m, travel, "cross")
    fields = dict(near=near, eyes=eyes, activity=activity, cross=np.c_[activity, pair])
    for mode in ("old", "flat", "wrong", "swap"):
        cols, _ = partners(old if mode == "old" else v, m, travel, mode)
        fields[mode] = np.c_[activity, cols]
    flags.update(
        all=m.any(1),
        three=m.sum(1) >= 3,
        no_line=(m * v["v"]).sum(1) == 0,
        one_line=(m * v["v"]).sum(1) == 1,
        nearby=(m & (v["distance"] < 600)).sum(1) >= 2,
        prior=(m & (signals[:, :, 4] > 0)).any(1),
        none=~(m & (signals[:, :, 4] > 0)).any(1),
    )
    return fields, flags, v


def updates(z, t, v):
    ix = np.flatnonzero(t["update"])
    h, e, a, age, m = (t[k][ix] for k in ("h", "hero", "a", "at", "other"))
    row = np.arange(len(ix))
    # Poses and estimated sight are always sampled at or before this hit.
    k = np.searchsorted(OFF, age, side="right") - 1
    assert ((OFF[k] <= age) & (OFF[k] > age - 8)).all()
    x = z["grid"][h, k]
    current = geometry(z["frame"], x[:, None], h, (z["seconds"][h] + OFF[k] / 64)[:, None])[:, 0]
    signals = t["recent"][ix]
    g = vectors(x, current, e, signals)
    prior = {key: val[ix] for key, val in v.items()}
    c = signals
    hero = z["x"][h, 1, e]
    core = np.c_[
        z["seconds"][h],
        e < 5,
        hero[:, [5, 6, 7, 13]],
        m.sum(1),
        t["extra"][ix],
        (t["death"][ix, a] <= age),
        c[row, e, 0],
        c[row, a, 0],
        c[row, a, 4],
    ]

    def context(geo):
        return np.c_[
            core,
            geo["u"][row, a],
            geo["b"][row, a],
            geo["w"][row, a],
            top(m, np.exp(-geo["distance"] / 450), geo["ready"], geo["v"], geo["aim"], geo["u"], geo["b"], geo["w"]),
        ]

    shot = top(m, c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3], c[:, :, 5], c[:, :, 6])
    stale = top(
        m,
        prior["signals"][:, :, 0],
        prior["signals"][:, :, 1],
        prior["signals"][:, :, 2],
        prior["signals"][:, :, 3],
        prior["signals"][:, :, 5],
        prior["signals"][:, :, 6],
    )
    pose = context(g)
    act = np.c_[pose, shot]

    def angle(geo, vectors):
        sep = np.linalg.norm(vectors - vectors[row, a, None], axis=-1) / 2
        turn = geo["b"][row, a, None]
        challenge = geo["u"] * geo["ready"]
        fire = challenge * (geo["signals"][:, :, 0] > 0)
        return np.c_[top(m, challenge * sep, fire, fire * sep, geo["v"] * sep, challenge * turn * sep)]

    real = angle(g, g["bearing"])
    reversed_vectors = rotate(g["bearing"], m)
    reversed_vectors[row, a] = g["bearing"][row, a]
    face = np.c_[act, real]
    fields = dict(
        bare=context(prior),
        stale=np.c_[context(prior), stale],
        frozen=np.c_[context(prior), shot],
        pose=pose,
        activity=act,
        cross=face,
        wrong=np.c_[act, angle(g, reversed_vectors)],
        past=np.c_[act, angle(prior, prior["bearing"])],
    )
    challengers = m & (g["v"] > 0)
    sep = np.linalg.norm(g["bearing"] - g["bearing"][row, a, None], axis=-1) / 2
    flags = dict(
        all=m.any(1),
        seen=challengers.any(1),
        none=~challengers.any(1),
        firing=(m & (c[:, :, 0] > 0)).any(1),
        wide=(challengers & (sep >= np.sin(np.deg2rad(15)))).any(1),
        shared=(g["v"][row, a] > 0) & challengers.any(1),
        clear=~(m & (c[:, :, 0] > 0)).any(1),
        early=age <= 64,
    )
    return ix, fields, flags


def predictions(z, h, split, target, fields):
    train = z["train"][split][:, h]
    held = z["test"][split][:, h]
    assert held.sum(0).max() <= 1 and not (train & held).any()
    keep = held.any(0)
    for x in fields.values():
        assert np.isfinite(x).all()
    bank = {k: np.zeros(len(h)) for k in fields}
    for tr, te in zip(train, held, strict=True):
        if not te.any():
            continue
        for name, p in bank.items():
            p[te] = odds(fields[name], tr, te, target, penalty=100)
    return keep, bank


def compare(d, split, mask, target, y, flags, bank, rows):
    for key, ref in [("cross", k) for k in bank if k != "cross"] + [
        ("activity", "eyes"),
        ("activity", "near"),
        ("eyes", "near"),
        ("activity", "pose"),
        ("activity", "frozen"),
        ("activity", "stale"),
        ("pose", "frozen"),
        ("pose", "stale"),
        ("pose", "near"),
        ("pose", "bare"),
    ]:
        if key not in bank or ref not in bank:
            continue
        for tag, v in flags.items():
            if tag != "all" and (
                split != "strict"
                or not (
                    (key == "cross" and ref in ("activity", "near", "stale"))
                    or (key == "activity" and ref in ("pose", "eyes"))
                    or (ref == "wrong" and tag == "three")
                )
            ):
                continue
            ix = mask & v
            if not ix.any():
                continue
            p = bank[key][ix]
            b = bank[ref][ix]
            a = (y[ix] - p) ** 2
            old = (y[ix] - b) ** 2
            win = old - a
            rows.append(
                dict(
                    task=target,
                    split=split,
                    scope=tag,
                    model=key,
                    ref=ref,
                    n=len(p),
                    hits=y[ix].sum(),
                    rate=y[ix].mean(),
                    forecast=p.mean(),
                    prior=b.mean(),
                    prior_score=old.mean(),
                    score=a.mean(),
                    gain=win.mean(),
                    **stats(d.iloc[ix], win),
                )
            )
            if tag == "all" and (
                ref == "activity"
                or (split == "strict" and (target in ("two", "two_update") or ref in ("pose", "near", "stale")))
            ):
                print(
                    split,
                    target,
                    key,
                    ref,
                    int(y[ix].sum()),
                    len(p),
                    round(old.mean(), 7),
                    round(a.mean(), 7),
                    round(win.mean(), 7),
                    round(rows[-1]["series_low"], 7),
                    round(rows[-1]["series_high"], 7),
                    flush=True,
                )


def alerts(z, t, index, task, mask, bank, lag, start, rows):
    r = z["r"][t["h"][index]]
    tick = z["tick"][t["h"][index]] + start
    shooter = t["hero"][index]
    for key in ("near", "pose", "cross", "activity"):
        if key not in bank:
            continue
        score = bank[key]
        for level in (0.1, 0.2, 0.3, 0.5):
            q = np.flatnonzero(mask & (score >= level))
            if not len(q):
                continue
            order = q[np.lexsort((shooter[q], -score[q], tick[q], r[q]))]
            ix = order[np.unique(r[order], return_index=True)[1]]
            good = ix[lag[ix] < 999]
            lead = (lag[good] - start[good]) / 64
            rows.append(
                dict(
                    task=task + "_alert",
                    model=key,
                    scope="first",
                    threshold=level,
                    split="strict",
                    n=len(ix),
                    hits=len(good),
                    forecast=score[ix].mean(),
                    rate=len(good) / len(ix),
                    lead=np.median(lead) if len(lead) else np.nan,
                    second=(lead >= 1).sum(),
                )
            )


def observed(t, flags, rows):
    first = t["first_tick"]
    second = t["target"]["two"]
    trade = t["target"]["trade"]
    finish = t["target"]["finish"]
    for tag, q in flags.items():
        rows.append(
            dict(
                task="summary",
                scope=tag,
                n=q.sum(),
                hits=(first[q] < 999).sum(),
                trade=(trade[q] < 999).sum(),
                two=(second[q] < 999).sum(),
                ordered=(t["unique"][q] & (second[q] < 999)).sum(),
                finish=(finish[q] < 999).sum(),
                repeat=(t["repeat"][q] < 999).sum(),
                simultaneous=((first[q] == second[q]) & (first[q] < 999)).sum(),
                first_wins=((trade[q] < 999) & (t["a"][q] == t["trader"][q]) & t["unique"][q]).sum(),
            )
        )


def examples(z, t, flags, bank, mask):
    ok = t["target"]["finish"] < 999
    for tag, scope in dict(
        split=flags["split"] & ok,
        close=flags["close"] & ok,
        hidden=flags["no_line"] & ok,
        miss=flags["two_lines"] & ~ok,
    ).items():
        q = np.flatnonzero(mask & scope)
        for k in q[np.argsort(-bank["cross"][q])[:2]]:
            h = t["h"][k]
            d = z["frame"].iloc[h]
            hero = t["hero"][k]
            ids = np.flatnonzero(t["mates"][k])
            slots = ids[z["geom"][h, 1, ids, hero, 3] > 0]
            print(
                "example",
                tag,
                z["r"][h],
                z["tick"][h],
                d.demo,
                d["round"],
                "killer",
                hero,
                "eyes",
                slots,
                "helpers",
                ids,
                "damage",
                t["when"][k, ids],
                "gunfire",
                t["events"][k, ids, 0],
                "trader",
                t["trader"][k] if t["target"]["trade"][k] < 999 else -1,
                t["target"]["trade"][k],
                round(bank["near"][k], 4),
                round(bank["activity"][k], 4),
                round(bank["cross"][k], 4),
                flush=True,
            )


def sight_frames(z, t):
    # Anonymous local cache. Keep only rays for the actual killer.
    h = t["h"]
    e = t["hero"]
    out = OUT / "iriscue-lines-local.npz"
    if not out.exists():
        left = []
        right = []
        for off in (0, 8, 16, 24, 32, 40, 48, 56, 64):
            if off == 0:
                ray = z["geom"][h, 1]
            elif off <= 24:
                with np.load(OUT / "gentiancue-lines-local.npz") as cached:
                    np.testing.assert_array_equal(cached["kills"], z["kills"])
                    ray = cached["g"][h, off // 8 - 1]
            elif off == 32:
                with np.load(OUT / "foxglovecue-lines-local.npz") as cached:
                    np.testing.assert_array_equal(cached["kills"], z["kills"])
                    ray = cached["g"][h]
            else:
                pos = z["grid"][h, 3 + off // 8]
                ray = geometry(z["frame"], pos[:, None], h, (z["seconds"][h] + off / 64)[:, None])[:, 0]
            row = np.arange(len(h))
            left.append(ray[row, :, e])
            right.append(ray[row, e])
        np.savez_compressed(out, kills=z["kills"][h], left=np.stack(left, 1), right=np.stack(right, 1))
    with np.load(out) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][h])
        return f["left"], f["right"]


def contrasts(d, angle, flags, trade, both, repeat, p, rows):
    """Absolute between-group differences with whole-series resampling."""
    names, ix = np.unique(d.series, return_inverse=True)
    rng = np.random.default_rng(381)
    drawn = rng.integers(len(names), size=(4000, len(names)))
    for scope in ("all", "clear", "start", "fresh"):
        for cut in [20, 30, 45] if scope == "all" else [30]:
            wide = (angle >= cut) & flags[scope]
            close = (angle < cut) & flags[scope]
            for key, y in dict(trade=trade, two=both, repeat=repeat, residual=trade - p).items():

                def ratio(q, y=y):
                    num = np.bincount(ix, weights=y * q)[drawn].sum(1)
                    den = np.bincount(ix, weights=q.astype(float))[drawn].sum(1)
                    return num / np.where(den > 0, den, np.nan)

                delta = ratio(wide) - ratio(close)
                lo, hi = np.nanquantile(delta, [0.025, 0.975])
                rows.append(
                    dict(
                        task="angle_" + key,
                        scope=scope,
                        threshold=cut,
                        split="strict",
                        n=wide.sum(),
                        hits=trade[wide].sum() if key == "trade" else np.nan,
                        other=close.sum(),
                        rate=y[wide].mean(),
                        prior=y[close].mean(),
                        gain=y[wide].mean() - y[close].mean(),
                        series_low=lo,
                        series_high=hi,
                    )
                )


def simultaneous(z, t, rows):
    """Matched named pair at the first sampled simultaneous sight."""
    left, right = sight_frames(z, t)
    valid = (left[:, :, :, 3] > 0) & t["mates"][:, None]
    live = (valid.sum(2) >= 2) & (z["remaining"][t["h"], None] > np.arange(9) * 8)
    obs = np.flatnonzero(live.any(1))
    age = live[obs].argmax(1)
    r = z["r"][t["h"][obs]]
    origin = z["tick"][t["h"][obs]]
    order = np.lexsort((origin, t["hero"][obs], origin + age * 8, r))
    _, keep = np.unique(np.c_[r, origin + age * 8, t["hero"][obs]][order], axis=0, return_index=True)
    ix = obs[order[keep]]
    age = age[order[keep]]
    h = t["h"][ix]
    e = t["hero"][ix]
    tick = z["tick"][h] + age * 8
    lead = 128 - age * 8
    visible = valid[ix, age]
    candidates = np.sort(np.argsort(np.where(visible, -left[ix, age, :, 6], 2), axis=1, kind="stable")[:, :2], axis=1)
    row = np.arange(len(ix))[:, None]
    x = z["grid"][h, 3 + age]
    delta = x[row, candidates, :3] - x[np.arange(len(ix)), e, None, :3]
    distance = np.linalg.norm(delta, axis=2)
    ray = unit(delta)
    angle = np.degrees(np.arccos((ray[:, 0] * ray[:, 1]).sum(1).clip(-1, 1)))
    current = left[ix, age][row, candidates]
    back = right[ix, age][row, candidates]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    fire = np.zeros((len(ix), 2))
    damage = np.zeros_like(fire)
    times = np.full((len(ix), 2), 999)
    finish = np.full_like(times, 999)
    repeat = np.full_like(times, 999)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"][h], z["r"][h] + 1])
    for n, (l, u) in enumerate(zip(lo, hi, strict=True)):
        _, at, i, j, gun, kind, hp = ev[l:u].T
        dt = at - tick[n]
        past = (dt > -32) & (dt <= 0) & (gun == 1)
        future = (dt > 0) & (dt <= lead[n]) & (gun == 1)
        for q, a in enumerate(candidates[n]):
            fire[n, q] = (past & (kind == 2) & (i == a)).sum()
            hit = (kind == 0) & (i == a) & (j == e[n]) & (hp > 0)
            damage[n, q] = (past & hit).sum()
            times[n, q] = dt[future & hit].min(initial=999)
            finish[n, q] = dt[future & (kind == 1) & (i == a) & (j == e[n])].min(initial=999)
            repeat[n, q] = dt[future & (kind == 1) & (i == e[n]) & (j == a)].min(initial=999)
    both = times.max(1) < 999
    trade = finish.min(1) < 999
    late = trade & (times.argmin(1) != finish.argmin(1)) & (times[:, 0] != times[:, 1])
    assert np.all(times[finish < 999] <= finish[finish < 999])
    near = np.c_[age, x[np.arange(len(ix)), e, 5], distance, x[row, candidates, 5]]
    pose = np.c_[near, current[:, :, 6], back[:, :, 6], back[:, :, 3]]
    activity = np.c_[pose, fire, damage]
    fields = dict(near=near, pose=pose, activity=activity, cross=np.c_[activity, angle, angle >= 30])
    flags = dict(
        all=age >= 0,
        split=angle >= 30,
        close=angle < 30,
        dual=fire.min(1) > 0,
        earlier=damage.max(1) > 0,
        clear=damage.max(1) == 0,
        start=age == 0,
        fresh=age > 0,
    )
    d = z["frame"].iloc[h]
    for tag, q in flags.items():
        if not q.any():
            continue
        rows.append(
            dict(
                task="pair",
                scope=tag,
                n=q.sum(),
                hits=both[q].sum(),
                rate=both[q].mean(),
                trade=trade[q].sum(),
                finish=late[q].sum(),
                repeat=(repeat[q].min(1) < 999).sum(),
                lead=np.median(age[q] / 8),
            )
        )
    print("pair", len(ix), both.sum(), trade.sum(), late.sum(), (angle >= 30).sum(), flush=True)
    for task, y in (("pair_trade", trade), ("pair_two", both)):
        mask, bank = predictions(z, h, "strict", y, fields)
        compare(d, "strict", mask, task, y, flags, bank, rows)
        if task == "pair_trade":
            assert mask.all()
            contrasts(d, angle, flags, trade, both, repeat.min(1) < 999, bank["activity"], rows)
    for tag, q in dict(wide=late & (angle >= 30), miss=~trade & (angle >= 30)).items():
        for n in np.flatnonzero(q)[:3]:
            print(
                "pair case",
                tag,
                z["r"][h[n]],
                tick[n],
                d.iloc[n].demo,
                d.iloc[n]["round"],
                e[n],
                candidates[n],
                round(angle[n], 2),
                fire[n],
                damage[n],
                times[n],
                finish[n],
                repeat[n],
                flush=True,
            )


def main():
    z, t = data()
    fields, flags, v = base_features(z, t)
    rows = []
    observed(t, flags, rows)
    cases = [(np.arange(len(t["h"])), fields, flags), updates(z, t, v)]
    for stage, (index, features, groups) in enumerate(cases):
        h = t["h"][index]
        d = z["frame"].iloc[h]
        for target, when in t["target"].items():
            if stage and target == "trade":
                continue
            task = target + ("_update" if stage else "")
            start = t["at"][index] if stage else np.zeros(len(index), int)
            lag = when[index]
            y = lag < 999
            assert (lag > start).all()
            for split in z["train"]:
                pool = (
                    features
                    if split == "strict"
                    else {
                        k: v
                        for k, v in features.items()
                        if k in ("activity", "cross", "pose", "eyes", "frozen", "stale", "bare")
                    }
                )
                mask, bank = predictions(z, h, split, y, pool)
                compare(d, split, mask, task, y, groups, bank, rows)
                if split == "strict":
                    alerts(z, t, index, task, mask, bank, lag, start, rows)
                    if task == "finish":
                        examples(z, t, groups, bank, mask)
    simultaneous(z, t, rows)
    pd.DataFrame(rows).to_csv(OUT / "iriscue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
