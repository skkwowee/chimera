"""Meranti: friendly shot order and recovery after initial injury.

Development only. Primary fixed before scoring: at injury +32 ticks,
does order vs state improve Brier for death of the injured player in
the next 128 ticks or through round end if sooner?

One row per qualifying Refugegrid injury at each separate landmark.
Require j and a teammate living and round ongoing. Episodes can overlap.
Lost is death, late death >=64 ticks after forecast, snap <=16.
Hit means new HP loss of any cause. Won is eventual round victory.
Help means a teammate deals gun HP to ANY opponent before j dies.
Same requires damage to the original attacker, Other means Help without
Same. Saved adds Same before any further injury to j. Durable adds j
survival. Initial attacker identity is only used to label outcomes.

Assume shared friendly state and visibility reports as in Zephyrview.
Wakeview's anonymous step and firearm proxies use 1100 and 2000 unit
radii over interpolated poses. Self excluded. Drop bins with a friendly
emission of same type. Only living reports pooled. No actual perception
assumed. Missing pulses zero.

Order adds discharge timing relative to repeated HP loss for j and
friends. Reverse reverses ally shots, Stale substitutes the same
duration through impact. Controls combines Rich with movement, proximity,
shared view and j pulses. Extra adds other teammates' step pulses.
Prior_ally substitutes preceding interval. Actual adds step interactions
with engagement and distance. Wrong rotates step counts among allies.

Actor rows at +32 forecast separately among living helpers. Share adds
potential same opponent as j, peer rotates flags. Now adds own estimated
step pulses since injury, Old preceding half second, Wrong another helper
cyclically or self if alone. Quiet has not fired since injury, no_view
adds no potential contact at cutoff. Pick compares one top helper per
injury with multiple candidates.

Positive gains favor named model over reference Brier or pick accuracy.
Series intervals condition on fixed predictions and are pointwise.
Steps omits two demos with no step messages. Alert takes first threshold
per side-round then highest risk. Alert gain is observed minus predicted
probability. Lead median seconds on hits, second count >=64 ticks, snap
<=16. Same, saved and dead count among all calls. Outcomes rows compare
post-hoc win rates vs Extra, with Help rate in rate column. Time alive
affects chances for teammates to act. No causal effect is identified.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from zephyrview16 import AGES, geometry


def logs(z, ep):
    data = np.load(OUT / "popfire-local.npz")["events"]
    log = np.zeros((len(ep), 10, 5, 224), np.int16)
    for index, e in enumerate(ep):
        r = z["r"][e]
        a, b = np.searchsorted(data[:, 0], [r, r + 1])
        _, t, i, j, gun, kind, value = data[a:b].T
        dt = t - z["tick"][e]
        ok = (dt >= -31) & (dt <= 192)
        use = ok & (kind == 0) & (value > 0) & (j >= 0)
        np.add.at(log[index, :, 0], (j[use], dt[use] + 31), value[use])
        shot = ok & (kind == 2) & (gun == 1) & (i >= 0)
        log[index, i[shot], 1, dt[shot] + 31] = 1
        death = ok & (kind == 1) & (j >= 0)
        log[index, j[death], 2, dt[death] + 31] = 1
        # Retrospective outcome only. No damage dealt as an input.
        dealt = use & (gun == 1) & (i >= 0) & (i // 5 != j // 5)
        log[index, i[dealt], 3, dt[dealt] + 31] = 1
        paid = dealt & (j == z["i"][e])
        log[index, i[paid], 4, dt[paid] + 31] = 1
    return log


def prepare(d, z, ep, raw, vis, sound, age):
    slot = np.arange(10)
    stage = z["off"].searchsorted(age)
    current = z["x"][ep, stage]
    good = (z["remaining"][ep] > age) & (current[np.arange(len(ep)), z["j"][ep], 5] > 0)
    side = slot // 5 == z["j"][ep, None] // 5
    good &= ((current[:, :, 5] > 0) & side).sum(1) >= 2
    good &= (np.abs(z["x"][ep, : stage + 1]).sum((2, 3)) > 0).all(1)
    ix = np.flatnonzero(good)
    e = ep[ix]
    r, j, tick = z["r"][e], z["j"][e], z["tick"][e]
    n = len(e)
    row = np.arange(n)
    pos = current[ix]
    old = z["x"][e, 5]
    live = pos[:, :, 5] > 0
    allies = side[ix] & live & (slot != j[:, None])
    distance = np.linalg.norm(pos[:, :, :3] - pos[row, j, None, :3], axis=2)
    i = np.where(allies, distance, 99999).argmin(1)
    nearest = distance[row, i]
    team = j[:, None] // 5 * 5 + (j[:, None] + np.arange(5)) % 5
    group = raw[ix[:, None], team]
    assert group[:, 0, 0, 31].min() > 0
    now = age + 32
    prior = group[:, :, 1, :32]
    shots = group[:, :, 1, 32:now]
    loss = group[:, :, 0, 32:now]
    end = group[:, :, :, now : now + 128]

    def first(arr):
        return np.where(arr.any(1), arr.argmax(1) + 1, 999)

    dead = first(end[:, 0, 2])
    harm = first(end[:, 0, 0] > 0)
    ally_dead = first(end[:, 1:, 2].any(1))
    enemy_dead = first((raw[ix, :, 2, now : now + 128].astype(bool) & ~side[ix, :, None]).any(1))
    counter = first(end[:, 1:, 3].any(1))
    own = first(end[:, 0, 3])
    answer = first(end[:, 1:, 4].any(1))
    saved = (answer < dead) & (answer < harm)
    same = answer < dead
    gone = dead < 999
    y = dict(
        lost=gone,
        late=gone & (dead >= 64),
        snap=dead <= 16,
        hit=harm < 999,
        recover=(harm == 999) & ~gone,
        help=counter < dead,
        returning=own < dead,
        ahead=(enemy_dead < np.minimum(dead, ally_dead)),
        won=d.win.to_numpy(int)[r] == (j < 5),
    )
    y.update(
        same=same,
        other=(counter < dead) & ~same,
        saved=saved,
        durable=same & ~gone,
        later_help=(counter < dead) & (counter >= 64),
        later_same=same & (counter >= 64),
    )
    x = pos[row, j]

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    speed = norm(x[:, :2] - old[row, j, :2])
    turn = abs(wrap(x[:, 3] - old[row, j, 3]))
    aligned = np.cos(np.deg2rad(pos[:, :, 3] - x[:, 3, None]))
    close = np.exp(-distance / 600) * allies
    armed = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0) & (pos[:, :, 14] <= 0) & live
    index = AGES.searchsorted(age)
    mask = vis[index, ix]
    current_view = mask.any(2)
    oldview = vis[AGES.searchsorted(0), ix].any(2)
    share = (mask & mask[row, j, None, :]).any(2) & allies
    visible = mask[row, j]
    g, _, _ = geometry(z, e, j, np.full(n, index), visible)
    hpmargin = (pos[:, :, 5] * side[ix]).sum(1)
    attack = shots[:, 1:].sum(2)
    personal = shots[:, 0].sum(1)
    repeated = loss[:, 0].sum(1)
    injured = loss[:, 1:].sum(2)
    sec = (tick + age - z["start"][e]) / 6400
    tools = np.c_[
        np.ones(n) * 4,
        j < 5,
        sec,
        sec**2,
        allies.sum(1),
        (live & ~side[ix]).sum(1),
        (live & ~side[ix]).sum(1) == 1,
        hpmargin / 500,
        x[:, 5] / 100,
        x[:, 5] <= 30,
        x[:, 6] / 100,
        x[:, 7] / 5000,
        (pos[:, :, 7] * side[ix]).sum(1) / 25000,
        armed[row, j],
        x[:, 9],
        x[:, 10],
        x[:, 14] > 0,
        x[:, 13],
        x[:, 8].clip(0, 30) / 30,
    ]
    scene = np.c_[
        speed / 100,
        turn / 90,
        nearest / 1500,
        close.max(1),
        close.sum(1),
        (close * armed).max(1),
        (aligned * close).sum(1),
        current_view[row, j],
        oldview[row, j],
        (current_view & allies).sum(1),
        share.any(1),
        current_view[row, i],
        g[:, :6],
    ]
    state = np.c_[
        group[:, 0, 0, 31] / 100,
        repeated / 100,
        (loss[:, 0] > 0).sum(1),
        repeated > 0,
        injured.sum(1) / 100,
        (injured > 0).sum(1),
        prior[:, 0].sum(1) / 5,
        prior[:, 1:].sum((1, 2)) / 5,
        personal / 5,
        personal > 0,
        attack.sum(1) / 5,
        (attack > 0).sum(1),
        attack.max(1) / 5,
    ]
    allyfire = shots[:, 1:].any(1)
    selfhit = loss[:, 0] > 0
    anyhit = loss.any(1)

    def ordered(a, b):
        f = first(a)
        last = np.where(a.any(1), age - a[:, ::-1].argmax(1), 0)
        q = first(b)
        final = np.where(b.any(1), age - b[:, ::-1].argmax(1), 0)
        return np.c_[
            f <= age // 2,
            last > age // 2,
            (f < q) & (q <= age),
            (last > final) & (final > 0),
            (last < final) & (last > 0),
            (final > f),
            np.where(f <= age, (age - f) / age, 0),
            np.where((last > 0) & (final > 0), (last - final) / age, 0),
        ]

    def timing(b):
        return np.c_[first(b) <= age // 2, b[:, -8:].any(1), np.where(b.any(1), 1 - b[:, ::-1].argmax(1) / age, 0)]

    actual = np.c_[ordered(allyfire, selfhit), ordered(allyfire, anyhit)]
    backwards = np.c_[ordered(allyfire[:, ::-1], selfhit), ordered(allyfire[:, ::-1], anyhit)]
    oldfire = prior[:, 1:, -age:].any(1)
    shifted = np.c_[ordered(oldfire, selfhit), ordered(oldfire, anyhit)]
    hand = shots[:, 0] > 0
    current_pulse = sound[ix, :, :, 4 : 4 + age // 8]
    last_pulse = sound[ix, :, :, 4 + age // 8 - 2 : 4 + age // 8]

    def cue(k):
        v = last_pulse[row, k]
        return np.c_[v.sum(2), v[:, :, -1]]

    teammate = (slot // 5 == j[:, None] // 5) & live
    cues = (current_pulse * teammate[:, :, None, None]).sum((1, 3)) / 5

    def area(b):
        counts = (b * teammate[:, :, None, None]).sum(1)
        return np.c_[counts.sum(2) / 5, counts.max(2) / 5, (counts > 0).sum(2), counts[:, :, -1] / 5]

    age_bins = age // 8
    mix = area(current_pulse)
    oldmix = area(sound[ix, :, :, 4 - age_bins : 4])
    earlymix = area(current_pulse[:, :, :, : age_bins // 2])
    latemix = area(current_pulse[:, :, :, -(age_bins // 2) :])
    # Distinguish the listener's own firing from other firearm emissions.
    # Narrower sensitivity drops bins in which the same listener shoots.
    active_shot = raw[ix, :, 1, 32:now].reshape(n, 10, -1, 8).any(-1)
    discount = area(current_pulse & ~active_shot[:, :, None, :])
    channels = area(current_pulse * (slot == j[:, None])[:, :, None, None])
    nearest_pulse = area(current_pulse * (slot == i[:, None])[:, :, None, None])
    allied = area(current_pulse * allies[:, :, None, None])
    preceding = sound[ix, :, :, 4 - age_bins : 4]
    stale = area(preceding * allies[:, :, None, None])
    teammate_motion = norm(pos[:, :, :2] - old[:, :, :2])
    freq = raw[ix, :, 1, 32:now].sum(-1)
    coverage = np.c_[
        (close * teammate_motion).sum(1) / 125,
        (close * freq).sum(1) / 5,
        (close * current_view).sum(1),
        (close * oldview).sum(1),
        (close * (freq > 0)).max(1),
        (close * share).max(1),
        (close * (teammate_motion > 20)).sum(1),
        norm(pos[row, i, :2] - x[:, :2]) / 1500,
    ]
    pressure = current_pulse[:, :, 0].sum(2)

    def exposed(count):
        which = count * allies
        return np.c_[
            (close * which).max(1),
            (armed * which).sum(1),
            (current_view * which).sum(1),
            (share * which).sum(1),
            (which * freq).sum(1) / 5,
            (which * teammate_motion).sum(1) / 100,
        ]

    nextfriend = np.zeros((n, 10), int)
    for q in range(10):
        other = (q + np.arange(1, 11)) % 10
        nextfriend[:, q] = other[allies[:, other].argmax(1)]
    shift = pressure[row[:, None], nextfriend]
    prior_damage = np.c_[
        loss[:, 0, -8:].sum(1) / 100,
        loss[:, 0, -16:].sum(1) / 100,
        loss[:, 1:, -8:].sum((1, 2)) / 100,
        (loss[:, 1:] > 0).sum((1, 2)),
        loss[:, 0].max(1) / 100,
    ]
    activity = np.c_[
        timing(hand),
        shots[:, 0, -8:].sum(1),
        shots[:, 1:, -8:].sum((1, 2)) / 3,
        shots[:, 0, -16:].sum(1) / 3,
        shots[:, 1:, -16:].sum((1, 2)) / 4,
    ]
    earlier_view = vis[index - 1, ix].any(2)
    change_view = np.c_[
        earlier_view[row, j],
        (earlier_view & allies).sum(1),
        (current_view & ~earlier_view & allies).sum(1),
        norm(x[:, :2] - z["x"][e, stage - 1, j, :2]) / 30,
        abs(wrap(x[:, 3] - z["x"][e, stage - 1, j, 3])) / 40,
    ]
    block = dict(
        base=tools,
        scene=scene,
        counts=state,
        actual=actual,
        reverse=backwards,
        stale=shifted,
        hp=np.c_[timing(selfhit), timing(anyhit)],
        fire=timing(allyfire),
        own=timing(hand),
        totals=cues,
        pulse=cue(j),
        peer=cue(i),
        history=np.c_[prior_damage, activity, change_view],
        mix=mix,
        prior=oldmix,
        early=earlymix,
        late=latemix,
        discount=discount,
        channels=channels,
        nearest=nearest_pulse,
        ally=allied,
        stale_ally=stale,
        coverage=coverage,
        linked=exposed(pressure),
        wrong=exposed(shift),
    )
    k = 0
    cols = {}
    for name, v in block.items():
        cols[name] = np.arange(k, k + v.shape[1])
        k += v.shape[1]
    base = np.r_[cols["base"], cols["scene"]]
    state = np.r_[base, cols["counts"]]
    order = np.r_[state, cols["actual"]]
    hp = np.r_[state, cols["hp"]]
    forms = dict(
        base=base,
        state=state,
        order=order,
        reverse=np.r_[state, cols["reverse"]],
        stale=np.r_[state, cols["stale"]],
        hp=hp,
        times=np.r_[hp, cols["fire"]],
        self=np.r_[hp, cols["own"]],
        joint=np.r_[hp, cols["fire"], cols["actual"]],
        team=np.r_[hp, cols["totals"]],
        listener=np.r_[hp, cols["totals"], cols["pulse"]],
        other=np.r_[hp, cols["totals"], cols["peer"]],
    )
    rich = np.r_[forms["times"], cols["history"]]
    forms.update(rich=rich, gun=np.r_[rich, cols["mix"][1::2]], step=np.r_[rich, cols["mix"][::2]])
    for key in ["mix", "prior", "early", "late", "discount", "channels"]:
        forms[key] = np.r_[rich, cols[key]]
    controls = np.r_[rich, cols["coverage"], cols["channels"]]
    extra = np.r_[controls, cols["ally"][::2]]
    forms.update(
        controls=controls,
        extra=extra,
        prior_ally=np.r_[controls, cols["stale_ally"][::2]],
        close_ally=np.r_[controls, cols["nearest"][::2]],
        actual=np.r_[extra, cols["linked"]],
        wrong=np.r_[extra, cols["wrong"]],
        focal=np.r_[rich, cols["channels"][1::2]],
        near_gun=np.r_[rich, cols["nearest"][1::2]],
        only_step=np.r_[rich, cols["channels"][::2]],
    )
    activity_info = dict(
        teammate_step=allied[:, 0] > 0,
        old_ally=stale[:, 0] > 0,
        exact=live.sum(1) == 10,
        answer=answer,
        gun=mix[:, 1] > 0,
        step=mix[:, 0] > 0,
        last=mix[:, -1] > 0,
        noshot=~(allyfire.any(1) | hand.any(1)),
        multiple=allies.sum(1) > 1,
        helpgun=(mix[:, 1] > channels[:, 1]),
        owngun=channels[:, 1] > 0,
        ownstep=channels[:, 0] > 0,
        live=live.sum(1),
        help_pulse=mix[:, 1] - channels[:, 1],
    )
    a = np.column_stack(list(block.values())).astype(float) / 2
    assert np.isfinite(a).all()
    t = dict(
        e=e,
        r=r,
        j=j,
        i=i,
        tick=tick,
        clock=tick + age,
        side=j // 5,
        dead=dead,
        harm=harm,
        first=counter,
        hp=x[:, 5],
        seen=visible.any(1),
        injury=repeated > 0,
        joined=allyfire.any(1),
        self_fire=hand.any(1),
        repeat=selfhit.sum(1),
        age=np.full(n, age),
        full=z["remaining"][e] >= age + 128,
    )
    t.update(activity_info)
    return t, y, a, forms


def evaluate(d, t, y, p, rows, age):
    r = t["r"]
    ci = bootstrap(d, r)
    for k, (key, label) in enumerate(y.items()):
        err = {name: (v[:, k] - label) ** 2 for name, v in p.items()}
        for name, ref in [
            ("state", "base"),
            ("order", "state"),
            ("order", "reverse"),
            ("order", "stale"),
            ("hp", "state"),
            ("times", "hp"),
            ("times", "self"),
            ("joint", "times"),
            ("team", "hp"),
            ("listener", "team"),
            ("listener", "other"),
            ("rich", "hp"),
            ("mix", "rich"),
            ("mix", "prior"),
            ("mix", "channels"),
            ("late", "early"),
            ("discount", "rich"),
            ("gun", "rich"),
            ("step", "rich"),
            ("mix", "gun"),
            ("extra", "controls"),
            ("extra", "prior_ally"),
            ("extra", "close_ally"),
            ("actual", "extra"),
            ("actual", "wrong"),
            ("focal", "rich"),
            ("focal", "near_gun"),
        ]:
            if age != 32 and (
                key not in ["lost", "help", "same", "other", "ahead"]
                or name not in ["order", "hp", "gun", "step", "mix", "extra", "focal"]
            ):
                continue
            if key in ("same", "other", "later_help", "later_same", "durable", "saved") and name not in (
                "extra",
                "actual",
                "step",
                "gun",
                "mix",
            ):
                continue
            rows.append(
                dict(
                    test="score",
                    age=age,
                    task=key,
                    model=name,
                    ref=ref,
                    n=len(r),
                    events=label.sum(),
                    rate=label.mean(),
                    estimate=p[name][:, k].mean(),
                    brier=err[name].mean(),
                    baseline=err[ref].mean(),
                    **ci(err[ref] - err[name]),
                )
            )


def actors(d, z, ep, raw, vis, sound, t, y, x, forms, rows):
    age = 32
    e = t["e"]
    idx = ep.searchsorted(e)
    assert np.all(ep[idx] == e)
    pos = z["x"][e, z["off"].searchsorted(age)]
    past = z["x"][e, z["off"].searchsorted(0)]
    j = t["j"]
    slot = np.arange(10)
    live = (pos[:, :, 5] > 0) & (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    g, i = np.where(live)
    r = t["r"][g]
    row = np.arange(len(g))
    s = j[g]
    frame = AGES.searchsorted(age)
    visible = vis[frame, idx[g], i]
    prior = vis[frame - 4, idx[g], i]
    seen = (visible & vis[frame, idx[g], s]).any(1)
    remembered = (visible & vis[frame - 4, idx[g], s]).any(1)
    contact, _, _ = geometry(z, e[g], i, np.full(len(g), frame), visible)
    user = pos[g, i]
    previous = past[g, i]
    gap = np.linalg.norm(user[:, :3] - pos[g, s, :3], axis=1)
    earlier = np.linalg.norm(previous[:, :3] - past[g, s, :3], axis=1)
    change = abs(wrap(user[:, 3] - previous[:, 3]))
    direction = np.cos(np.deg2rad(user[:, 3] - pos[g, s, 3]))
    nextally = np.r_[row[1:], row[0]]
    first = np.searchsorted(g, g)
    peer = np.where(g[nextally] == g, nextally, first)
    history = raw[idx[g], i, :, 32:64]
    shot = history[:, 1].sum(1)

    def firstevent(a):
        return np.where(a.any(1), a.argmax(1) + 1, 999)

    future = raw[idx[g], i, :, 64:192]
    hit = firstevent(future[:, 3])
    match = firstevent(future[:, 4])
    anyhit = hit < t["dead"][g]
    same = match < t["dead"][g]
    np.testing.assert_array_equal(np.bincount(g, anyhit) > 0, y["help"])
    np.testing.assert_array_equal(np.bincount(g, same) > 0, y["same"])
    labels = dict(any=anyhit, same=same, other=anyhit & ~same, late=anyhit & (hit >= 64))
    active = (user[:, 8] > 0) & (user[:, 9] == 0) & (user[:, 14] <= 0)
    motion = np.c_[
        gap / 1500,
        np.exp(-gap / 600),
        (gap - earlier) / 125,
        direction,
        change / 90,
        np.linalg.norm(user[:, :2] - previous[:, :2], axis=1) / 125,
        user[:, 5] / 100,
        user[:, 7] / 5000,
        active,
        shot / 5,
        shot > 0,
        history[:, 0].sum(1) / 100,
        prior.any(1),
        contact[:, :6],
    ]
    own = sound[idx[g], i, 0]

    def tone(b):
        return np.c_[b.sum(1), b.any(1), b[:, -1], b.any(1) * np.exp(-gap / 600)]

    blocks = dict(
        base=x[g][:, forms["extra"]] * 2,
        motion=motion,
        share=np.c_[seen, remembered],
        peer=np.c_[seen[peer], remembered[peer]],
        now=tone(own[:, 4:8]),
        old=tone(own[:, :4]),
        wrong=tone(own[peer, 4:8]),
        gun=tone(sound[idx[g], i, 1, 4:8]),
    )
    m = 0
    cols = {}
    for k, b in blocks.items():
        cols[k] = np.arange(m, m + b.shape[1])
        m += b.shape[1]
    design = np.column_stack(list(blocks.values())).astype(float) / 2
    base = np.r_[cols["base"], cols["motion"]]
    share = np.r_[base, cols["share"]]
    specs = dict(base=base, share=share, peer=np.r_[base, cols["peer"]])
    for k in ["now", "old", "wrong", "gun"]:
        specs[k] = np.r_[share, cols[k]]
    p = fit(d, r, design, np.column_stack(list(labels.values())), specs)
    for scope, mask in [("all", r >= 0), ("quiet", shot == 0), ("no_view", ~visible.any(1) & (shot == 0))]:
        ci = bootstrap(d, r[mask])
        for col, (k, a) in enumerate(labels.items()):
            if scope != "all" and k not in ("same", "any"):
                continue
            err = {m: (q[mask, col] - a[mask]) ** 2 for m, q in p.items()}
            for name, ref in [
                ("share", "base"),
                ("share", "peer"),
                ("now", "share"),
                ("now", "old"),
                ("now", "wrong"),
                ("gun", "share"),
            ]:
                rows.append(
                    dict(
                        test="actor",
                        scope=scope,
                        age=age,
                        task=k,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        events=a[mask].sum(),
                        rate=a[mask].mean(),
                        estimate=p[name][mask, col].mean(),
                        brier=err[name].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )
    eligible = t["multiple"][g]
    for col, (key, a) in enumerate(labels.items()):
        if key not in ("any", "same"):
            continue

        def pick(prob):
            k = np.flatnonzero(eligible)
            order = k[np.lexsort((i[k], -prob[k], g[k]))]
            return order[np.unique(g[order], return_index=True)[1]]

        ref = pick(p["share"][:, col])
        for name in ["base", "share", "now", "old", "wrong", "gun", "nearest"]:
            choose = pick(-gap if name == "nearest" else p[name][:, col])
            assert np.array_equal(g[choose], g[ref])
            good = choose[a[choose]]
            delay = (hit if key == "any" else match)[good]
            rows.append(
                dict(
                    test="pick",
                    age=age,
                    task=key,
                    model=name,
                    ref="share",
                    n=len(choose),
                    events=len(good),
                    rate=a[choose].mean(),
                    baseline=a[ref].mean(),
                    lead=np.median(delay) / 64,
                    second=(delay >= 64).sum(),
                    **bootstrap(d, r[choose])(a[choose].astype(float) - a[ref]),
                )
            )


def calls(d, t, y, p, rows, age):
    r = t["r"]
    key = 2 * r + t["side"]
    for target, levels, names in [
        ("lost", [0.4, 0.6], ["state", "order", "rich", "focal"]),
        ("help", [0.25, 0.4, 0.6], ["rich", "controls", "extra", "prior_ally"]),
        ("same", [0.15, 0.25], ["controls", "extra"]),
        ("later_help", [0.1, 0.15], ["controls", "extra"]),
    ]:
        if age != 32 and target != "lost":
            continue
        for name in names:
            q = p[name][:, list(y).index(target)]
            for cut in levels:
                k = np.flatnonzero(q >= cut)
                order = k[np.lexsort((t["j"][k], -q[k], t["clock"][k]))]
                idx = order[np.unique(key[order], return_index=True)[1]]
                if len(idx) < 20:
                    continue
                good = idx[y[target][idx]]
                wait = t[{"lost": "dead", "help": "first", "same": "answer", "later_help": "first"}[target]][good]
                rows.append(
                    dict(
                        test="alert",
                        age=age,
                        task=target,
                        model=name,
                        cut=cut,
                        n=len(idx),
                        events=len(good),
                        rate=len(good) / len(idx),
                        false=len(idx) - len(good),
                        estimate=q[idx].mean(),
                        same=y["same"][idx].sum(),
                        saved=y["saved"][idx].sum(),
                        dead=y["lost"][idx].sum(),
                        lead=np.median(wait) / 64 if len(good) else np.nan,
                        second=(wait >= 64).sum(),
                        snap=(wait <= 16).sum(),
                        won=y["won"][idx].mean(),
                        rounds=len(np.unique(key)),
                        **bootstrap(d, r[idx])(y[target][idx] - q[idx]),
                    )
                )
                if age == 32 and name == "extra" and target == "help" and cut == 0.4:
                    for label in ["same", "other"]:
                        sub = idx[y[label][idx]]
                        if len(sub):
                            z = sub[np.argmax(q[sub])]
                            print(
                                label,
                                t["e"][z],
                                r[z],
                                t["j"][z],
                                q[z],
                                t["first"][z],
                                t["answer"][z],
                                t["dead"][z],
                                y["won"][z],
                            )
    if age != 32:
        return
    # Post hoc interpretation only. Time alive can directly affect the
    # chance for teammates to join. These are not treatment effects.
    for scope, mask in dict(
        same=y["same"],
        different=y["other"],
        none=~y["help"],
        new_report=t["teammate_step"] & ~t["old_ally"],
        persistent=t["teammate_step"] & t["old_ally"],
        absent=~t["teammate_step"],
        quiet=t["noshot"],
        quiet_steps=t["noshot"] & t["teammate_step"],
    ).items():
        q = p["extra"][mask, list(y).index("won")]
        rows.append(
            dict(
                test="outcomes",
                age=age,
                scope=scope,
                n=mask.sum(),
                events=y["help"][mask].sum(),
                rate=y["help"][mask].mean(),
                same=y["same"][mask].sum(),
                dead=y["lost"][mask].sum(),
                saved=y["saved"][mask].sum(),
                won=y["won"][mask].mean(),
                estimate=q.mean(),
                **bootstrap(d, r[mask])(y["won"][mask] - q),
            )
        )
    # Event coverage sensitivity. Omit demos lacking player_sound steps
    # in retrospective scoring, never use presence as a predictor.
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()
    log = np.load(OUT / "popfire-local.npz")["events"]
    ok = np.isin(groups[r], groups[log[log[:, 5] == 3, 0]])
    order = np.lexsort((t["j"], t["clock"]))
    first = order[np.unique(key[order], return_index=True)[1]]
    for scope, eligible in dict(
        steps=ok,
        full=t["full"],
        ten=t["exact"],
        first=np.isin(np.arange(len(r)), first),
        quiet=t["noshot"],
        unseen=~t["seen"],
        multiple=t["multiple"],
    ).items():
        ci = bootstrap(d, r[eligible])
        for target, name, ref in [
            ("lost", "order", "state"),
            ("lost", "focal", "rich"),
            ("help", "extra", "controls"),
            ("same", "extra", "controls"),
            ("other", "extra", "controls"),
        ]:
            a = y[target][eligible]
            k = list(y).index(target)
            e = (p[name][eligible, k] - a) ** 2
            b = (p[ref][eligible, k] - a) ** 2
            rows.append(
                dict(
                    test="scope",
                    age=age,
                    scope=scope,
                    task=target,
                    model=name,
                    ref=ref,
                    n=len(a),
                    events=a.sum(),
                    rate=a.mean(),
                    brier=e.mean(),
                    baseline=b.mean(),
                    **ci(b - e),
                )
            )


def run():
    d = development()[0]
    z = read()
    with np.load(OUT / "zephyrview-rays-local.npz") as f:
        ep, vis = f["ep"], f["visible"]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        np.testing.assert_array_equal(f["ep"], ep)
        sound = f["sound"]
    raw = logs(z, ep)
    rows = []
    for age in [16, 24, 32]:
        t, y, x, forms = prepare(d, z, ep, raw, vis, sound, age)
        p = fit(d, t["r"], x, np.column_stack(list(y.values())), forms)
        evaluate(d, t, y, p, rows, age)
        calls(d, t, y, p, rows, age)
        if age == 32:
            actors(d, z, ep, raw, vis, sound, t, y, x, forms, rows)
    pd.DataFrame(rows).to_csv(OUT / "merantiview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
