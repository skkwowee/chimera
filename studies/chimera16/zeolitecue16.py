"""Zeolite. How much warning survives a teammate's first reaction?

Development spectator study expanding Yarrow. Forecast at +32 ticks
after any fresh nonfatal preplant opposing gun injury where both shooter
and victim were alive on the injury tick. Keep every other living player,
either side, with no firearm discharge or opposing HP exchange from
impact -31 through +32 inclusive and at least one living enemy. Every
living enemy is a candidate. No future poses, actions, round duration
or outcomes select a candidate. Overlapping clocks and two participants
of the same later event can appear repeatedly.

Primary fixed before fitting. Strict summed six-state Brier, naming the
first unique opposing gun HP opponent in impact ticks 96..192, with no
personal shot or opposing HP through tick 95. Early, tied and missing
contacts count as null. The opponent need not be quiet. Direct fits
event occurrence then identity from delayed contacts. Timing instead
forecasts any first unique opponent in ticks 33..192, then prices each
candidate by the probability of respecting the one-second lead given
that contact. Estimate conditional timing only on actual training links.
No actual held link or intervening event enters any forecast.

Other tests exploratory. Compare static, moving and reversed projections,
candidate reassignment, common versus individual timing and refresh.
At +32 project the last 16 ticks of XY displacement in eight steps of
8 ticks, capped at 250 units per second. Stop if eye or torso crosses a
wall. Test sight to head and torso at 16,32,64 ticks ahead against map
geometry and smoke fixed at +32. Hold stance and orientation fixed. No
floor, masking or intention inference. Nothing verifies that a player
saw or heard a contact. This is not player advice.

Pooled uses an actor-level quiet price instead of one per prospective
enemy. Price rotates the individual quiet prices among surviving enemies.
Mixed uses the direct occurrence fit and the identity fit on all first
contacts. Still and Reverse keep the same actor probability inputs but
refit identity and timing after dropping or reversing candidate-specific
future geometry. They retain velocity, current bearings and aggregate
action evidence. Safe means the forecast player kills that opponent
in the two seconds from the first hit and stays alive to that horizon
or to round end. Cause is unrestricted for subsequent deaths. Multiply
by conditional Safe probability given delayed contact, using a training
average, candidate-specific model or mismatched prices. Traded counts
the actor falling to this opponent followed strictly later by the
opponent dying to a teammate of the actor, both by that same deadline.

Use fold-standardized ridge logistics and choice models with penalty
80. Strict excludes team, event and map. Other refits overlap. Higher
gain lowers loss or improves accuracy. Series intervals hold predictions
fixed. Score every eligible actor, including early and missing contacts.
First_clock keeps one injury per round, first_actor one actor per round.
Call selects the highest named probability for a single actor at the first
threshold crossing per round. Budget100 is a retrospective coverage check.
Matched uses the same actor and clock under the union of two forecasts.
Alert lead in seconds is measured from +32. HP timing uses the first
gun exchange, action timing the first personal shot or opposing HP.
Wrong, early and other errors refer to named predictions, regardless
of whether an entirely different fight happens elsewhere. Slots on
printed examples are one-based. Prior_active counts predicted rivals
that fired or exchanged opposing HP in the 64 ticks up to forecast.
Rival_early counts their early personal actions in the next 63 ticks.
Silent_both requires a correct delayed name plus a full second of clean
lead on the rival too. Mutual also requires a clean prior second and
the same unique first gun exchange in both directions. Both directions
receive separate weight. For Mutual multiply the timing forecast by the
rival eligibility mask (One), then by a constant or learned conditional
probability of a mutual first exchange given a qualified late exchange
(Average, Specific). Both combines the reciprocal specific forecasts by
geometric mean, capping total mass at one per player. A named contact does not imply the
forecast player shoots first, survives, or wins the exchange.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from irokocue16 import logistic
from peonycue16 import slot
from quincecue16 import odds
from redbudcue16 import identity
from reticlepath16 import movement
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats
from yarrowcue16 import bearing, load, norm, scan, wrap


def cohort():
    g = load()
    scan(g)
    p = g["future"][:, 3]
    live = p[:, :, 5] > 0
    opp = live[:, None, :] & (np.arange(10)[None, :, None] // 5 != np.arange(10) // 5)
    viable = live & g["quiet"] & (g["first"] > 32) & opp.any(2) & (g["remaining"][:, None] >= 32)
    q, i = np.where(viable)
    assert ((g["i"][q] != i) & (g["j"][q] != i)).all()
    j = np.arange(5) + 5 * (1 - i[:, None] // 5)
    ok = live[q[:, None], j]
    out = g["hz"][q, i]
    inc = g["hz"][q, :, i]
    pair = np.minimum(out, inc)
    hp = pair.min(1)
    count = (out == hp[:, None]).sum(1) + (inc == hp[:, None]).sum(1)
    who = pair.argmin(1)
    row = np.arange(len(q))
    lead = g["first"][q, i]
    any_contact = (count == 1) & (hp <= 192)
    assert np.all(lead <= hp) and (hp > 32).all()
    assert np.all(ok[row, who % 5][any_contact])
    give = (out.min(1) == hp) & any_contact
    late = any_contact & (lead >= 96)
    frame = development()[0].iloc[g["r"]].reset_index(drop=True)
    frame["seconds"] = (g["tick"] + 32 - g["start"]) / 64
    z = dict(
        q=q,
        i=i,
        j=j,
        ok=ok,
        first=any_contact,
        yes=late,
        give=give,
        hp=hp,
        who=who,
        lead=lead,
        outcome=who % 5,
        r=g["r"][q],
        tick=g["tick"][q] + 32,
        frame=frame.iloc[q].reset_index(drop=True),
        side=g["i"][q] // 5 == i // 5,
        allframes=frame,
    )
    print(
        "players",
        len(i),
        "events",
        len(np.unique(q)),
        ok.sum(),
        "contacts",
        any_contact.sum(),
        "late",
        late.sum(),
        "give",
        give[late].sum(),
        flush=True,
    )
    return g, z


def follow(g, z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    n = len(g["r"])
    rates = np.zeros((n, 10, 2), int)
    end = np.full((n, 10), 999)
    by = np.full((n, 10), -1)
    shot = np.full((n, 10), 999)
    active = shot.copy()
    for k, (r, t) in enumerate(zip(g["r"], g["tick"], strict=True)):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, time, i, j, gun, kind, hp = raw[lo:hi].T
        dt = time - t
        recent = (dt > 0) & (dt <= 32) & (i >= 0)
        for key, mask in enumerate([(kind == 2) & (gun == 1), kind == 3]):
            np.add.at(rates[k, :, key], i[recent & mask], 1)
        dead = (kind == 1) & (j >= 0) & (dt > 32) & (dt <= 320)
        end[k, j[dead]] = dt[dead]
        by[k, j[dead]] = i[dead]
        after = (i >= 0) & (dt > 32) & (kind == 2) & (gun == 1)
        np.minimum.at(shot[k], i[after], dt[after])
        hurt = (kind == 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (dt > 32) & (hp > 0)
        np.minimum.at(active[k], i[hurt | after], dt[hurt | after])
        np.minimum.at(active[k], j[hurt], dt[hurt])
    q, i, j = z["q"], z["i"], z["who"]
    limit = z["hp"] + 128
    lives = (end[q, i] > limit) & z["first"]
    finished = (end[q, j] <= limit) & (by[q, j] == i) & z["first"]
    fallen = (end[q, i] <= limit) & (by[q, i] == j) & z["first"]
    friend = (by[q, j] >= 0) & (by[q, j] // 5 == i // 5) & (by[q, j] != i)
    traded = fallen & (end[q, j] > end[q, i]) & (end[q, j] <= limit) & friend
    z.update(
        safe=lives & finished,
        lives=lives,
        kill=finished,
        fall=fallen,
        traded=traded,
        own_end=end[q, i],
        their_end=end[q, j],
        shot=shot[q, i],
    )
    g.update(rates=rates)
    table = np.full((len(g["r"]), 10), -1)
    table[q, i] = np.arange(len(q))
    peer = table[q[:, None], z["j"]]
    known = peer >= 0
    mirror = peer.clip(min=0)
    actual = z["outcome"]
    row = np.arange(len(q))
    back = mirror[row, actual]
    linked = known[row, actual] & z["yes"] & z["yes"][back] & (z["who"][back] == i)
    assert (z["hp"][linked] == z["hp"][back[linked]]).all()
    z.update(mutual=linked, linked=known, mirror=mirror, rival_lead=active[q[:, None], z["j"]])
    print("mutual", linked.sum(), flush=True)


def probes(g, z):
    q, i, j, valid = z["q"], z["i"], z["j"], z["ok"]
    p = g["future"][:, 3]
    recent = g["future"][:, 1]
    v = (p[:, :, :3] - recent[:, :, :3]) * 0.5
    v[:, :, 2] = 0
    v *= np.minimum(1, 31.25 / norm(v).clip(min=1))[:, :, None]
    v *= ((p[:, :, 5] > 0) & (recent[:, :, 5] > 0))[:, :, None]
    head = p[:, :, :3].copy()
    head[:, :, 2] += 64 - 18 * p[:, :, 11]
    body = p[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * p[:, :, 11]
    usable = np.unique(q)
    frame = z["allframes"].iloc[usable].reset_index(drop=True)
    bank = clouds(frame)
    # Use live unordered links once and store both directional scores.
    test = np.zeros((len(p), 10, 10), bool)
    u, w = np.where(valid)
    test[q[u], i[u], j[u, w]] = True
    test |= test.transpose(0, 2, 1)
    result = np.zeros((len(q), 5, 3, 4), dtype="f")
    for name, indices in frame.groupby("map").indices.items():
        meshdata = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, meshdata)
        rows = usable[indices]
        actor = np.flatnonzero(np.isin(q, rows))
        ix = np.searchsorted(rows, q[actor])
        local, source, target = np.where(test[rows])
        origin = rows[local]
        aim = p[origin, source, 3]
        pos = head[origin, source]
        high = head[origin, target]
        low = body[origin, target]
        ids = indices[local]

        def update(
            shift,
            out,
            t,
            pos=pos,
            local=local,
            source=source,
            high=high,
            target=target,
            low=low,
            scene=scene,
            ids=ids,
            aim=aim,
            rows=rows,
            ix=ix,
            actor=actor,
        ):
            a = pos + shift[local, source]
            b = high + shift[local, target]
            c = low + shift[local, target]
            ray = clear(scene, a, b) | clear(scene, a, c)
            valid_ray = np.flatnonzero(ray)
            ray[valid_ray] &= ~obscured(bank, ids[valid_ray], a[valid_ray], c[valid_ray])
            pointed = np.exp(-np.abs(wrap(bearing(b - a) - aim)) / 20) * ray
            near = np.exp(-norm(b - a) / 800)
            cube = np.zeros((len(rows), 10, 10, 3), dtype="f")
            cube[local, source, target] = np.c_[ray, pointed, near * ray] * t
            first = cube[ix[:, None], i[actor, None], j[actor]]
            opposite = cube[ix[:, None], j[actor], i[actor, None]]
            block = result[actor, :, out]
            result[actor, :, out] = np.maximum(block, np.concatenate([first, opposite[:, :, 1:2]], 2))

        update(np.zeros_like(v[rows]), 0, 1.0)
        for out, sign in [(1, 1), (2, -1)]:
            for k, shift in enumerate(movement(scene, head[rows], body[rows], sign * v[rows])):
                if k:
                    update(shift, out, [0, 1, 0.8, 0.5][k])
        del update, mesh, scene, meshdata
    assert not result[~valid].any()
    return result


def features(g, z, paths):
    q, i, j = z["q"], z["i"], z["j"]
    ok = z["ok"]
    p = g["future"][:, 3]
    old = g["pose"][:, 5]
    me = p[q, i]
    row = q[:, None]
    enemy = p[row, j]
    own = me[:, None]
    delta = enemy[:, :, :3] - own[:, :, :3]
    gap = norm(delta)
    axis = bearing(delta)
    me_aim = np.exp(-np.abs(wrap(axis - own[:, :, 3])) / 20)
    rival_aim = np.exp(-np.abs(wrap(axis + 180 - enemy[:, :, 3])) / 20)
    previous = np.exp(-np.abs(wrap(axis - old[q, i, None, 3])) / 20)
    latest = g["future"][:, 1]
    myself = own[:, :, :3] - latest[q, i, None, :3]
    move = enemy[:, :, :3] - latest[row, j, :3]
    speed = norm(myself)
    closing = (myself * delta).sum(2) / gap.clip(min=1)
    running = -(move * delta).sum(2) / gap.clip(min=1)
    nearby = np.exp(-gap / 800)
    burst = g["rates"][row, j, 0]
    steps = (g["rates"][row, j, 1] > 0) & (gap <= 1100)
    shooter = g["i"][row]
    wounded = g["j"][row]
    primary = (shooter == j) | (wounded == j)
    active = p[:, :, 5] > 0
    allies = active[q] & (i[:, None] // 5 == np.arange(10) // 5)
    player_count = allies.sum(1)
    contact = np.where(z["side"], g["j"][q], g["i"][q])
    near_duel = np.exp(-norm(me[:, :3] - old[q, contact, :3]) / 800)
    clear, forward, reverse = (paths[:, :, k] for k in range(3))

    def cols(*items):
        return np.stack(np.broadcast_arrays(*items, gap)[:-1], axis=2).astype(float) * ok[:, :, None]

    pair = cols(
        nearby,
        me_aim,
        rival_aim,
        me_aim * rival_aim,
        nearby * me_aim,
        nearby * rival_aim,
        np.abs(delta[:, :, 2]),
        enemy[:, :, 5],
        enemy[:, :, 7],
        primary,
        burst > 0,
        steps,
        clear[:, :, 0],
        clear[:, :, 1],
        clear[:, :, 3],
    )
    action = cols(previous, norm(move), closing, running, closing * nearby, running * nearby)
    static = np.concatenate([pair, action], 2)
    route = np.concatenate([static, forward], 2)
    back = np.concatenate([static, reverse], 2)
    # Area and actions across all living opponents predict occurrence.
    actor = np.c_[
        me[:, 5],
        me[:, 7],
        me[:, 8] > 0,
        speed[:, 0],
        player_count,
        ok.sum(1),
        z["side"],
        near_duel,
        np.abs(wrap(me[:, 3] - old[q, i, 3])),
        z["frame"].seconds.to_numpy(),
    ]
    event = np.c_[actor, pair[:, :, [0, 3, 4, 5, 12, 13, 14]].max(1), forward.max(1), action[:, :, 4:].max(1)]
    terms = np.concatenate([route, np.broadcast_to(actor[:, None, :], (len(q), 5, actor.shape[1]))], axis=2)
    price = np.concatenate([terms, np.broadcast_to(event[:, None, [11, 12, 13, 18, 20]], (len(q), 5, 5))], axis=2)
    peer = np.tile(np.arange(5), (len(q), 1))
    for count in range(2, 6):
        u, w = np.where(ok & (ok.sum(1) == count)[:, None])
        peer[u, w] = np.roll(w.reshape(-1, count), 1, axis=1).ravel()
    assert (ok[np.arange(len(ok))[:, None], peer] == ok).all()
    z.update(
        peer=peer,
        near_duel=near_duel,
        speed=speed[:, 0] * 4,
        clear=clear[:, :, 0] > 0,
        opening=forward[:, :, 0] > 0,
        aim=me_aim,
        turn=me_aim - previous,
        range=gap,
    )
    return dict(actor=actor, event=event, route=route, back=back, static=static, price=price)


def conditional(x, z, train, test, condition, target, other=None):
    a = np.where(train & condition)[0]
    real = x[a, z["outcome"][a]]
    probes = x[test]
    if other is not None:
        real[:, 21:25] = other[a, z["outcome"][a]]
        probes[:, :, 21:25] = other[test]
    mean = real.mean(0)
    scale = real.std(0)
    scale = np.where(scale < 1e-6, 1, scale)
    matrix = np.c_[np.ones(len(a)), ((real - mean) / scale).clip(-6, 6)]
    beta = logistic(matrix, target[a], penalty=80)
    return expit(beta[0] + ((probes - mean) / scale).clip(-6, 6) @ beta[1:])


def fit(g, z, x, split):
    train, test = g["folds"][split]
    q = z["q"]
    any_first = z["first"]
    late = z["yes"]
    all_events = z | dict(yes=any_first)
    n = len(q)
    group = ["direct", "timing", "pooled", "price", "mixed"]
    first_names = ["full"]
    if split == "strict":
        first_names += ["reverse", "still"]
        group += ["reverse", "still"]

    def bank(keys):
        return {k: np.zeros((n, 5)) for k in keys}

    any_bank = bank(first_names)
    late_bank = bank(group)
    safe = bank(["average", "specific", "wrong"])
    mutual = bank(["one", "average", "specific", "both"])
    for it, (tr, te) in enumerate(zip(train, test, strict=True)):
        a = tr[q]
        b = te[q]
        if not b.any():
            continue
        assert not (a & b).any()
        chosen = z["peer"][b]
        rows = np.arange(b.sum())[:, None]
        occurrence = odds(x["event"], a, b, any_first)[:, None]
        direct = odds(x["event"], a, b, late)[:, None]
        names = identity(x["route"], a, b, all_events)
        late_names = identity(x["route"], a, b, z)
        first = occurrence * names
        any_bank["full"][b] = first
        quiet = conditional(x["price"], z, a, b, any_first, late)
        pooled = odds(x["event"], a & any_first, b, late)[:, None]
        full = first * quiet
        allowed = z["linked"][b]
        mask = a & late & z["linked"][np.arange(n), z["outcome"]]
        rate = conditional(x["price"], z, a, b, mask, z["mutual"])
        mutual["one"][b] = full * allowed
        mutual["average"][b] = full * allowed * z["mutual"][mask].mean()
        mutual["specific"][b] = full * allowed * rate
        late_bank["timing"][b] = full
        late_bank["direct"][b] = direct * late_names
        late_bank["mixed"][b] = direct * names
        late_bank["price"][b] = first * quiet[rows, chosen]
        late_bank["pooled"][b] = first * pooled
        price = conditional(x["price"], z, a, b, late, z["safe"])
        safe["average"][b] = full * z["safe"][a & late].mean()
        safe["specific"][b] = full * price
        safe["wrong"][b] = full * price[rows, chosen]
        if split == "strict":
            for name, control in (("reverse", "back"), ("still", "static")):
                controlled = occurrence * identity(x[control], a, b, all_events)
                any_bank[name][b] = controlled
                alt = x["price"]
                # Reuse all actor summaries, replace only projections
                # in the link price for the motion control.
                other = x[control][:, :, 21:25] if name == "reverse" else np.broadcast_to(0.0, (len(q), 5, 4))
                factor = conditional(alt, z, a, b, any_first, late, other)
                late_bank[name][b] = controlled * factor
        if split == "strict" and it % 20 == 0:
            print("fold", it, flush=True)
    keep = test[:, q].any(0)
    src = mutual["specific"]
    rev = src[z["mirror"], z["i"][:, None] % 5]
    pair = np.sqrt(src * rev)
    mutual["both"] = pair / np.maximum(pair.sum(1, keepdims=True), 1.0)
    assert keep.sum() == test[:, q].sum()
    for collection in (any_bank, late_bank, safe, mutual):
        for p in collection.values():
            assert (p.sum(1) < 1 + 1e-9).all() and not p[~z["ok"]].any() and np.isfinite(p).all()
            assert not p[~keep].any()
    return keep, dict(any=any_bank, late=late_bank, safe=safe, mutual=mutual)


def labels(z, task):
    event = {"any": z["first"], "late": z["yes"], "safe": z["yes"] & z["safe"], "mutual": z["mutual"]}[task]
    return np.where(event, z["outcome"], 5)


def scopes(z, used):
    result = dict(all=used)
    r = z["r"]
    tick = z["tick"]
    ids = np.where(used)[0]
    order = ids[np.lexsort((z["i"][ids], tick[ids], r[ids]))]
    select = order[np.unique(r[order], return_index=True)[1]]
    first = np.zeros(len(used), bool)
    first[select] = True
    clock = np.zeros(r.max() + 1)
    clock[r[select]] = tick[select]
    result.update(
        first_actor=first,
        first_clock=used & (tick == clock[r]),
        ally=used & ~z["side"],
        support=used & z["side"],
        moving=used & (z["speed"] >= 150),
        held=used & (z["speed"] <= 30),
        visible=used & z["clear"].any(1),
        hidden=used & ~z["clear"].any(1),
        opening=used & ~z["clear"].any(1) & z["opening"].any(1),
    )
    return result


def compare(z, split, used, groups, rows):
    for task, bank in groups.items():
        label = labels(z, task)
        target = np.eye(6)[label]
        links = label < 5
        metrics = {}
        for name, p in bank.items():
            mass = p.sum(1)
            vector = np.c_[p, 1 - mass]
            actual = vector[np.arange(len(label)), label]
            metrics[name] = dict(
                brier=((vector - target) ** 2).sum(1),
                marginal=(mass - links) ** 2,
                error=(label != p.argmax(1)).astype(float),
                nll=-np.log(actual.clip(min=1e-12)),
            )
        if task == "late":
            pairs = [(k, "timing") for k in bank if k != "timing"] + [("direct", "pooled"), ("direct", "mixed")]
        elif task == "mutual":
            pairs = [("one", "both"), ("average", "specific"), ("specific", "both")]
        elif task == "safe":
            pairs = [("average", "specific"), ("wrong", "specific")]
        else:
            pairs = [(k, "full") for k in bank if k != "full"]
        for ref, name in pairs:
            tests = {"all": used}
            if (ref, name) == ("direct", "timing") and split == "strict":
                tests = scopes(z, used)
            for measure in metrics[name]:
                for scope, mask in tests.items():
                    if scope != "all" and measure != "brier":
                        continue
                    use = mask & links if measure == "error" else mask
                    if use.sum() < 5:
                        continue
                    a = metrics[ref][measure][use]
                    b = metrics[name][measure][use]
                    rec = dict(
                        split=split,
                        task=task,
                        metric=measure,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=use.sum(),
                        events=links[use].sum(),
                        base=a.mean(),
                        score=b.mean(),
                        gain=(a - b).mean(),
                        previous=bank[ref][use].sum(1).mean(),
                        forecast=bank[name][use].sum(1).mean(),
                        old=(bank[ref][use].argmax(1) == label[use]).sum(),
                        correct=(bank[name][use].argmax(1) == label[use]).sum(),
                        **stats(z["frame"].loc[use], a - b),
                    )
                    rows.append(rec)
                    if scope == "all" and measure == "brier":
                        print(
                            "score",
                            split,
                            task,
                            ref,
                            name,
                            rec["n"],
                            rec["events"],
                            rec["old"],
                            rec["correct"],
                            *[round(rec[k], 8) for k in ("base", "score", "gain", "series_low", "series_high")],
                            flush=True,
                        )


def calls(g, z, split, used, groups, rows):
    q = z["q"]
    r = z["r"]
    tick = z["tick"]

    def strongest(prob):
        ids = np.where(used)[0]
        order = ids[np.lexsort((z["i"][ids], -prob[ids], tick[ids], r[ids]))]
        first = np.r_[True, (np.diff(tick[order]) != 0) | (np.diff(r[order]) != 0)]
        return order[first]

    def initial(idx):
        return idx[np.unique(r[idx], return_index=True)[1]]

    def story(k, opponent, role, name, prob):
        row = q[k]
        src = z["i"][k]
        j = z["j"][k, opponent[k]]
        frame = z["frame"].iloc[k]
        print(
            "example",
            name,
            role,
            frame.demo,
            frame["round"],
            round(frame.seconds, 4),
            r[k],
            tick[k],
            slot(g["i"][row]),
            slot(g["j"][row]),
            "forecast",
            slot(src),
            slot(j),
            round(prob[k], 4),
            "actual",
            slot(z["who"][k]) if z["first"][k] else "none",
            *[z[key][k] - 32 for key in ("lead", "hp", "own_end", "their_end")],
            "give",
            z["give"][k],
            "speed",
            round(z["speed"][k], 2),
            "open",
            z["opening"][k, opponent[k]],
            "clear",
            z["clear"][k, opponent[k]],
            flush=True,
        )

    for task, bank in groups.items():
        label = labels(z, task)
        participating = {
            "any": ["full"],
            "late": ["direct", "timing", "pooled", "reverse", "still"],
            "safe": ["specific", "average"],
            "mutual": ["specific", "both", "one", "average"],
        }[task]
        pair = participating[:2]
        shared = np.maximum.reduce([bank[k].max(1) for k in pair])
        common = strongest(shared)
        for name, p in bank.items():
            if name not in participating:
                continue
            pred = p.max(1)
            opponent = p.argmax(1)
            success = label == opponent
            top = strongest(pred)
            high = np.zeros(r.max() + 1)
            np.maximum.at(high, r[top], pred[top])
            level = np.sort(high)[-100]
            rules = [("budget100", level, initial(top[pred[top] >= level]))]
            if split == "strict":
                thresholds = (0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.4, 0.5)
                edges = np.array([0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.4, 0.5, 0.7])
                bins = np.digitize(pred, edges) - 1
                for b in np.unique(bins[used]):
                    m = used & (bins == b)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            model=name,
                            metric="calibration",
                            n=m.sum(),
                            threshold=edges[b],
                            events=success[m].sum(),
                            rate=success[m].mean(),
                            forecast=pred[m].mean(),
                        )
                    )
            else:
                thresholds = (0.10,)
            for cut in thresholds:
                rules.append(("call", cut, initial(top[pred[top] >= cut])))
                if name in pair:
                    rules.append(("matched", cut, initial(common[shared[common] >= cut])))
            for how, cut, ids in rules:
                if len(ids) == 0:
                    continue
                good = ids[success[ids]]
                early = z["lead"][ids] < 96
                assigned = (z["outcome"][ids] == opponent[ids]) & z["first"][ids]
                delayed = assigned & ~early

                def mean_lag(key, good=good):
                    return (z[key][good].mean() - 32) / 64 if len(good) else np.nan

                rec = dict(
                    split=split,
                    task=task,
                    model=name,
                    metric=how,
                    threshold=cut,
                    n=len(ids),
                    forecast=pred[ids].mean(),
                    events=len(good),
                    rate=len(good) / len(ids),
                    false=len(ids) - len(good),
                    early=early.sum(),
                    premature=(assigned & early).sum(),
                    wrong=(~early & z["first"][ids] & ~assigned).sum(),
                    absent=(~early & ~z["first"][ids]).sum(),
                    late=delayed.sum(),
                    prior_active=(~z["linked"][ids, opponent[ids]]).sum(),
                    rival_early=(z["rival_lead"][ids, opponent[ids]] < 96).sum(),
                    silent_both=(delayed & (z["rival_lead"][ids, opponent[ids]] >= 96)).sum(),
                    mutual=(delayed & z["mutual"][ids]).sum(),
                    own_shot=(early & (z["shot"][ids] == z["lead"][ids])).sum(),
                    early_gun_hp=(early & (z["hp"][ids] < 96)).sum(),
                    damage=mean_lag("hp"),
                    action=mean_lag("lead"),
                    give=z["give"][good].sum(),
                    safe=z["safe"][good].sum(),
                    lives=z["lives"][good].sum(),
                    fall=z["fall"][good].sum(),
                    trade=z["traded"][good].sum(),
                )
                rows.append(rec)
                if split == "strict" and how == "budget100":
                    print(
                        "budget",
                        task,
                        name,
                        rec["events"],
                        round(100 * rec["forecast"], 2),
                        rec["early"],
                        rec["wrong"],
                        rec["absent"],
                        rec["safe"],
                        round(rec["damage"], 3),
                        flush=True,
                    )
                    if task != "late" or name != "timing":
                        continue
                    by_score = ids[np.argsort(-pred[ids])]
                    opening = z["opening"][np.arange(len(q)), opponent] & ~z["clear"][np.arange(len(q)), opponent]
                    for reason, condition in [
                        ("safe", success & z["safe"]),
                        ("turn", success & opening),
                        ("fallen", success & z["fall"]),
                        ("trade", success & z["traded"]),
                        ("early", (z["lead"] < 96) & z["first"] & (opponent == z["outcome"])),
                        ("wrong", ~success & z["yes"]),
                        ("nothing", z["lead"] > 192),
                    ]:
                        ranked = by_score[condition[by_score]]
                        if len(ranked):
                            story(ranked[0], opponent, reason, name, pred)


def main():
    g, z = cohort()
    follow(g, z)
    x = features(g, z, probes(g, z))
    rows = []
    for split in g["folds"]:
        used, groups = fit(g, z, x, split)
        compare(z, split, used, groups, rows)
        calls(g, z, split, used, groups, rows)
    pd.DataFrame(rows).to_csv(OUT / "zeolitecue.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
