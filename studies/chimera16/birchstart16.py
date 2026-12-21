"""Opening defensive roles and sustained site coverage. Development only.

At exactly 10 s after freeze, fix the radar site nearest the carrier,
or use attacking concentration if dropped. Each live CT has 20 labels
at half-second spacing from +0.5 to +10s, within 650 directed route units
and alive. Stable requires 16 of 20 plus the final sample. Wide repeats
at 850, Continuous requires every sample, Worker six of the final eight
and the final sample. Three missing late windows are ended rounds with
no later success. Use the development folds, excluding tournament, both
teams and map in Strict. Train pooled CT logistic heads for Stable and
ridge estimates for other tasks, scoring each active defender equally.

Body includes current HP, equipment, positions, speed, freeze-end routes,
relative access and pressure. Move adds trajectory and personal access
changes with Lag and Peer controls. Role adds paired CT and T movement,
Sound adds combined possible sight, step and gunfire cues. Zone and Path
compare nonlinear distance and speed terms with and without trajectories.
Nominees select at most one defender per round, highest Stable score.
High rows are .8 calls by map. Score and calibration comparisons are
development diagnostics and do not establish operational confidence.

Reactions use CT and T slots still alive at the pause. Choose the nearest
enemy within 1100 at 8.5 or 9s. Step contrasts an in-radius emission from
that enemy at 8-9s with no estimated in-radius opposing step. Require
demo coverage, no sampled potential enemy sight for that CT at 8, 8.5
and 9s and no nearby enemy gunfire. The second comparison uses nearby
enemy gunfire within 1800 or possible sight. Signals do not establish
hearing, actual vision or intent. Match exposed CTs to controls in other
rounds of the same demo by separation, movement, aim trend, site and gear.
Rounds can contribute multiple CT observations, with series uncertainty.
Turn measures yaw improvement in degrees from 9 to 10s toward the enemy
position relative to the observer at 9s. Compare prior turns over 7-8s.
New_turn subtracts prior turn. Support uses the nearest living teammate
at 8s. Approach and Support compare route access changes over those two
one-second windows. Reaction gain means exposed minus control.

Win overlays start with held Zephyrblend double. Add_flow measures
focused-site access of each defender times the best OTHER defender's
alternate-site access. Subtract this product at 8s from its value at
10s, both with the 10s focus and survivors. Access is exp(-route/850).
Apply only for movers with a different CT near an enemy at one of
8.5, 9, 9.5 or 10s. Multiply by .08 and the mover's one minus opening
exposure, then subtract the sum from T victory probability within
existing feasible bounds. Pair_dual uses .16. Clock and Review indicate
training variants. Scores here are equally weighted within the opening
sample. Higher gain means lower Brier. Series intervals are pointwise,
conditional on forecasts. Many controls and scales were explored on the
same overlapping panels. This is a spectator analysis, not causal.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK, WIN
from scipy.special import expit
from shoalgap16 import estimates
from yarnflow16 import SIDE
from zephyrstart16 import backup, ridge, spawn


def actor(v, j):
    return np.take_along_axis(v, j, 1)


def raw():
    d, h = development()[:2]
    with np.load(OUT / "islegrid-local.npz") as f:
        ix = np.flatnonzero(d.seconds.to_numpy()[f["r"]] == 10)
        r = f["r"][ix]
        tick = f["tick"][ix]
        folds = {s: (f[s + "_train"][:, ix], f[s + "_test"][:, ix]) for s in SPLITS}
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(OUT / "yarnflow-strict-factors-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"][ix])
        danger = f["drive"][ix]
        focus = f["focus"][ix]
        assert not f["disabled"][ix].any()
    with np.load(OUT / "wakeroute-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"][ix])
        route = f["dist"][ix]
    with np.load(OUT / "zephyrstart-local.npz") as f:
        where = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][where])
        xyz = f["xyz"][where]
    past = OUT / "birchstart-path-local.npz"
    if past.exists():
        with np.load(past) as f:
            np.testing.assert_array_equal(f["r"], r)
            prefix = f["dist"]
    else:
        pos = np.concatenate([xyz[:, None], h[r, :, :, :3]], axis=1)
        prefix = (
            spawn(frame.iloc[np.repeat(np.arange(len(r)), pos.shape[1])].reset_index(drop=True), pos.reshape(-1, 10, 3))
            .reshape(len(r), -1, 2, 10)
            .astype("f")
        )
        np.savez(past, r=r, dist=prefix)
    # Outcome-only archive. At 10s, +5s is present for every round.
    # Three rounds have ended by 20s, so later presence is impossible.
    with np.load(OUT / "arborstart-routes-local.npz") as f:
        first = np.searchsorted(f["r"], r)
        second = first + 1
        np.testing.assert_array_equal(f["r"][first], r)
        np.testing.assert_array_equal(f["r"][second], r + 1)
        traj = f["dist"]
    row = np.arange(len(r))
    p = traj[first, :, focus]
    q = traj[second, :, focus]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    good = group[r] == group[r + 2]
    assert (d.seconds.to_numpy()[r[good] + 2] == 20).all()
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(good, f["remaining"][ix] > 640)
    np.testing.assert_allclose(p[:, 0], prefix[row, -1, focus], atol=0.001)
    np.testing.assert_allclose(p[good, -1], q[good, 0], atol=0.001)
    time1 = (p <= 650) & (h[r + 1, -11:, :, 5] > 0)
    time2 = (q <= 650) & (h[np.where(good, r + 2, r), -11:, :, 5] > 0) & good[:, None, None]
    future = np.concatenate([time1[:, 1:], time2[:, 1:]], axis=1)
    lead = future[:, :, 5:].sum(2) > future[:, :, :5].sum(2)
    at = time1[:, 0]
    live = h[r, -1, :, 5] > 0
    y = dict(
        lead=lead[:, -1],
        durable=(lead.sum(1) >= 16) & lead[:, -1],
        continuous=lead.all(1),
        CT_win=1 - frame.win.to_numpy(),
    )
    held = future.sum(1)
    final = future[:, -1]
    stable = (held >= 16) & final
    by_actor = dict(final=final, stable=stable, continuous=future.all(1), worker=(future[:, -8:].sum(1) >= 6) & final)
    y["person"] = stable[:, 5:].any(1)
    y["handoff"] = y["durable"] & ~y["person"]
    alive = np.concatenate(
        [h[r + 1, -10:, :, 5] > 0, (h[np.where(good, r + 2, r), -10:, :, 5] > 0) & good[:, None, None]], axis=1
    )
    wide = (np.concatenate([p[:, 1:], q[:, 1:]], axis=1) <= 850) & alive
    by_actor.update(wide=(wide.sum(1) >= 16) & wide[:, -1], survived=alive[:, -1])
    return frame, r, ix, tick, folds, h[r], route, focus, prefix, danger, live, at, y, by_actor


def pulses(r, x, tick, live):
    # Event fields are count, age within a 32 tick bin, radius and source xyz.
    with np.load(OUT / "demosound-local.npz") as f:
        a = f["events"][r, :, :5, 1]
        available = f["available"][r]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, :, 5:, :5]
    pos = x[:, -9:, :, :3]
    enemy = pos[:, :, None, :5, :]
    ct = pos[:, :, 5:, None, :]
    legal = live[:, None, 5:, None] & live[:, None, None, :5]
    near = (np.linalg.norm(enemy - ct, axis=4) <= 1100) & legal
    gap = np.zeros((len(x), 8, 5, 5), bool)
    i, b, t = np.where(a[:, :, :, 0] > 0)
    assert (a[i, b, t, 2] == 1100).all()
    weight = a[i, b, t, 1, None, None] / 32
    assert np.all((weight >= 0) & (weight <= 1))
    loc = weight * pos[i, b, 5:] + (1 - weight) * pos[i, b + 1, 5:]
    gap[i, b, :, t] = np.linalg.norm(loc - a[i, b, t, None, 3:6], axis=2) <= 1100
    gap = gap & legal
    seen = seen & legal
    # Firearm reports are exposure proxies only. Distances to the emitter
    # are linearly interpolated. No claim about sound-specific attenuation.
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    fire = np.zeros_like(gap)
    assert np.all(e[:, 0][1:] >= e[:, 0][:-1])
    active = (e[:, 5] == 2) & (e[:, 4] > 0) & (e[:, 2] >= 0) & (e[:, 2] < 5)
    c = e[active]
    loc = np.searchsorted(r, c[:, 0]).clip(max=len(r) - 1)
    age = tick[loc] - c[:, 1]
    sel = (r[loc] == c[:, 0]) & (age >= 0) & (age < 256)
    i = loc[sel]
    b = 7 - age[sel] // 32
    s = c[sel, 2]
    weight = age[sel, None, None] % 32 / 32
    poses = weight * pos[i, b] + (1 - weight) * pos[i, b + 1]
    delta = poses[:, 5:] - poses[np.arange(len(i)), s, None]
    j, k = np.where(np.linalg.norm(delta, axis=2) <= 1800)
    fire[i[j], b[j], k, s[j]] = True
    fire = fire & legal
    return near, seen, gap, fire, available


def sample():
    f, r, ix, tick, folds, h, route, focus, prefix, danger, live, at, y, by_actor = raw()
    near, seen, step, fire, available = pulses(r, h, tick, live)
    n = len(f)
    row = np.arange(n)
    ct = (SIDE == 1) & live
    T = (SIDE == 0) & live
    peer = rotate(live)
    area = route[row, focus]
    away = route[row, 1 - focus]
    start = prefix[row, :, focus]
    home = np.exp(-area / 850) * live[:, None]
    remote = np.exp(-away / 850) * live[:, None]
    alt0 = prefix[row, :, 1 - focus]
    hx = np.exp(-start / 850) * live[:, None]
    center = home[:, -1]
    alt = remote[:, -1]
    advance = center - home[:, 0]
    shift = alt - remote[:, 0]
    old = hx[:, -5] - hx[:, -9]
    recent = center - home[:, -3]
    speed = np.linalg.norm(h[:, -1, :, :3] - h[:, -3, :, :3], axis=2)
    prior_speed = np.linalg.norm(h[:, -3, :, :3] - h[:, -5, :, :3], axis=2)
    hp = h[:, -1, :, 5]
    equip = h[:, -1, :, 7]
    pose = h[:, -1, :, :3]
    gap = np.linalg.norm(pose[:, :, None] - pose[:, None], axis=3)
    legal = live[:, None] & live[:, :, None]
    foe = np.where(legal & (SIDE[:, None] != SIDE), gap, 9999)
    friend = np.where(legal & (SIDE[:, None] == SIDE) & ~np.eye(10, dtype=bool), gap, 9999)
    nearest = foe.argmin(2)
    same_side = friend.argmin(2)
    inside = (area[:, -1] <= 650) & live
    visited = ((start[:, 1:] <= 650) & live[:, None]).sum(1)
    cheap = (center >= alt) & live
    transition = (center - alt) - (home[:, 0] - remote[:, 0])

    def spread(v):
        return np.broadcast_to(v[:, None], live.shape)

    def pad(v):
        return np.c_[np.zeros_like(v, dtype=bool), v]

    def signals(v):
        return pad(v.any((1, 3)))

    immediate = signals(near[:, 5:])
    cue = signals(step[:, 4:6])
    prior = signals(near[:, 5:7])
    shoot = signals(fire[:, 4:6])
    visible = signals(seen[:, 5:7])
    noise = cue | visible | shoot
    travel = (center - home[:, -3]) - (hx[:, -5] - hx[:, -7])
    gate = backup(immediate).astype(bool)
    kept = (center > home[:, 0]) & (at | inside)
    with np.load(OUT / "pressgrid-local.npz") as w:
        holder = w["carrier"][r]

    def combine(*terms):
        return np.stack([np.where(live, v, 0) for v in terms], 2).astype(float)

    body = combine(
        area[:, -1] / 1000,
        away[:, -1] / 1000,
        center,
        alt,
        start[:, -1] / 1000,
        at,
        np.tanh((start[:, -1] - 650) / 100),
        np.tanh((area[:, -1] - 650) / 150),
        speed / 220,
        hp / 100,
        equip / 5000,
        np.exp(-foe.min(2) / 950),
        np.exp(-friend.min(2) / 750),
        start[:, 0] / 2000,
        alt0[:, 0] / 2000,
        danger,
        immediate,
        gate,
        backup(center),
        backup(alt),
        spread((center * holder).sum(1)),
        spread((center * T).sum(1)),
    )
    # Current speed is unsigned. The motion block adds signed individual route changes.
    move = combine(
        advance * 5,
        recent * 8,
        shift * 5,
        transition * 4,
        prior_speed / 220,
        speed / 220 - prior_speed / 220,
        kept,
        (hx[:, -1] - hx[:, -5]) * 5,
        hx[:, -1] - hx[:, -9],
        visited / 17,
        (start[:, -5] - start[:, -1]) / 400,
        (home[:, -1] - home[:, 0]) * 5 * gate,
    )
    previous_move = combine(
        old * 5,
        (hx[:, -5] - hx[:, -7]) * 8,
        (np.exp(-alt0[:, -5] / 850) - np.exp(-alt0[:, -9] / 850)) * 5,
        old * 4,
        np.linalg.norm(h[:, -5, :, :3] - h[:, -7, :, :3], axis=2) / 220,
        np.linalg.norm(h[:, -5, :, :3] - h[:, -7, :, :3], axis=2) / 220
        - np.linalg.norm(h[:, -7, :, :3] - h[:, -9, :, :3], axis=2) / 220,
        (old > 0) & (start[:, -5] <= 650),
        old * 5,
        hx[:, -5] - hx[:, -13],
        (start[:, 1:-4] <= 650).mean(1),
        (start[:, -9] - start[:, -5]) / 400,
        old * 5 * gate,
    )
    # Partner complementarity: a focused anchor plus a distinct defender
    # on the other site, reserve replacing the closest slot or split movement.
    other = backup(alt)
    rival = actor(center, nearest)

    def pairs(s, j):
        return combine(
            center * other,
            center * backup(center),
            center - backup(center),
            actor(center, j),
            actor(s, j) * 5,
            rival,
            actor(s, nearest) * 5,
            backup(s * 5),
            (center - backup(center)).clip(0) * actor(s, j) * 5,
            advance * 5 * other,
            actor(transition, j) * 4,
            spread((T * s).sum(1)) * 3,
            spread((s * holder).sum(1)) * 4,
            actor(immediate, j),
            actor(gate, j) * recent * 6,
            actor(cheap, j),
        )

    role = pairs(advance, same_side)
    links = combine(
        prior,
        cue,
        visible,
        shoot,
        backup(prior),
        backup(cue),
        backup(visible),
        backup(shoot),
        travel * 5 * cue,
        travel * 5 * backup(cue),
        recent * 8 * noise,
        recent * 8 * backup(noise),
    )
    moved = move[row[:, None], peer]
    altrole = role[row[:, None], peer]
    wrong = links[row[:, None], peer]
    models = dict(
        body=body,
        move=np.dstack([body, move]),
        lag=np.dstack([body, previous_move]),
        peer=np.dstack([body, moved]),
        role=np.dstack([body, move, role]),
        other=np.dstack([body, move, altrole]),
        sound=np.dstack([body, move, role, links]),
        swap=np.dstack([body, move, role, wrong]),
    )
    # A transient pass through the radar boundary need not become a hold.
    # Separate uninterrupted presence, radial bins and whether a player
    # is moving through this site toward the second objective or a rival.
    observed = (start[:, -9:] <= 650) & live[:, None]
    run = np.cumprod(observed[:, ::-1], axis=1).sum(1)
    gap_then = np.linalg.norm(h[:, -5, :, None, :3] - h[:, -5, None, :, :3], axis=-1)
    gain = (gap_then[row[:, None], np.arange(10), nearest] - foe.min(2)) / 450
    dist0 = start[:, -1]
    radial = start[:, -5] - dist0
    walk = (speed / 200).clip(0, 1.5)
    inside = at.astype(float)
    fast = walk * inside
    fixed = combine(
        inside * center,
        inside * alt,
        dist0 <= 450,
        dist0 <= 250,
        dist0 <= 100,
        area[:, -1] <= 450,
        area[:, -1] <= 250,
        np.tanh((area[:, -1] - 300) / 150),
        fast,
        fast * center,
        inside * (1 - walk),
        inside * immediate,
        inside * gate,
        inside * backup(center),
    )
    state = combine(
        run / 9,
        run >= 5,
        observed.mean(1),
        observed[:, 0],
        observed[:, -2],
        inside * (run == 1),
        inside * radial / 450,
        inside * shift * 5,
        inside * np.maximum(-advance, 0) * 5,
        gain * inside,
        speed * gain * inside / 200,
        inside * fast * (advance > 0),
        inside * (speed < 90),
        inside * (prior_speed < 90),
        fast * shift * 5,
        inside * actor(advance, nearest) * 5,
    )
    models.update(
        zone=np.dstack([body, fixed]),
        path=np.dstack([body, fixed, move, state]),
        unrelated=np.dstack([body, fixed, moved, state[row[:, None], peer]]),
    )
    # Winner overlays are fixed calculations evaluated with held probabilities.
    unit = 0.16 * (1 - danger).clip(0) * ct
    delta = unit * advance * gate
    with np.load(OUT / "zephyrstart-adjust-local.npz") as z:
        np.testing.assert_allclose(delta.sum(1), -2 * z["delta"][ix], atol=1e-7)
    return dict(
        delta=delta,
        f=f,
        ct=ct,
        by_actor=by_actor,
        folds=folds,
        models=models,
        at=at,
        r=r,
        gate=gate,
        center=center,
        alt=alt,
        immediate=immediate,
        advance=advance,
        same_side=same_side,
        nearest=nearest,
        shift=shift,
        unit=unit,
        speed=speed,
        prior=prior,
        cue=cue,
        recent=recent,
        travel=travel,
        peer=peer,
        start=start,
        noise=noise,
        cheap=cheap,
        prior_speed=prior_speed,
        visible=visible,
        old=old,
        home=home,
        remote=remote,
        hx=hx,
        alt0=alt0,
        live=live,
        T=T,
        h=h,
        seen=seen,
        fire=fire,
        step=step,
        y=y,
        equip=equip,
        available=available,
    )


def logit(x, y, tr, te):
    a = x[tr].astype(float)
    mu = a.mean(0)
    sd = a.std(0).clip(0.04)
    u = np.c_[np.ones(len(a)), ((a - mu) / sd).clip(-4, 4)]
    v = np.c_[np.ones(te.sum()), ((x[te] - mu) / sd).clip(-4, 4)]
    penalty = np.eye(u.shape[1]) * 90
    penalty[0, 0] = 0
    b = np.zeros(len(penalty))
    for _ in range(9):
        p = expit(u @ b)
        g = u.T @ (p - y[tr]) + penalty @ b
        h = u.T @ ((p * (1 - p))[:, None] * u) + penalty
        step = np.linalg.solve(h, g)
        b -= step
        if np.max(abs(step)) < 1e-5:
            break
    assert np.max(abs(step)) < 1e-3
    return expit(v @ b)


def personal(z, rows):
    f = z["f"]
    ii, j = np.where(z["ct"])
    names = ["final", "stable", "continuous", "worker"]
    y = np.stack([z["by_actor"][k][ii, j] for k in names], 1).astype(float)
    for s, (train, test) in z["folds"].items():
        use = test.any(0)
        selected = use[ii]
        p = {}
        for key, x in z["models"].items():
            if s != "strict" and key not in ("body", "move", "role", "sound", "path", "zone"):
                continue
            a = x[ii, j]
            pred = np.full_like(y, np.nan)
            for tr, te in zip(train, test, strict=True):
                if te.any():
                    pred[te[ii]] = ridge(a, y, tr[ii], te[ii], reg=100)
                    pred[te[ii], 1] = logit(a, y[:, 1], tr[ii], te[ii])
            p[key] = pred.clip(0.001, 0.999)
        tests = [("body", "move"), ("move", "role"), ("role", "sound"), ("zone", "path"), ("move", "path")]
        if s == "strict":
            tests += [("lag", "move"), ("peer", "move"), ("other", "role"), ("swap", "sound"), ("unrelated", "path")]
        for group, sub in dict(
            all=selected, inside=selected & z["at"][ii, j], outside=selected & ~z["at"][ii, j]
        ).items():
            if s != "strict" and group != "all":
                continue
            for a, b in tests:
                x = p[a][sub]
                q = p[b][sub]
                label = y[sub]
                gain = (x - label) ** 2 - (q - label) ** 2
                ci, n, up = estimates(f.iloc[ii[sub]], gain)
                for l, task in enumerate(names):
                    rows.append(
                        dict(
                            mode="player_" + group,
                            split=s,
                            ref=a,
                            model=b,
                            label=task,
                            n=len(x),
                            events=label[:, l].sum(),
                            prior=x[:, l].mean(),
                            post=q[:, l].mean(),
                            score=((q[:, l] - label[:, l]) ** 2).mean(),
                            gain=gain[:, l].mean(),
                            low=ci[0, l],
                            high=ci[1, l],
                            series=n,
                            up=up[l],
                        )
                    )
        if s == "strict":
            z["held"] = {}
            for k, v in p.items():
                assert np.isfinite(v).all()
                t = np.zeros((len(f), 10))
                t[ii, j] = v[:, names.index("stable")]
                z["held"][k] = t
            np.savez(OUT / "birchstart-player-local.npz", r=z["r"], stable=z["by_actor"]["stable"], **z["held"])


def confidence(z):
    def cover(a):
        return 1 - np.prod(1 - a, axis=1)

    role = z["held"]
    mask = z["gate"]
    ct = z["ct"]
    center = z["center"]
    alt = z["alt"]
    close = z["immediate"]
    advance = z["advance"]
    partner = z["same_side"]
    enemy = z["nearest"]
    moved = z["delta"]
    switch = z["shift"]
    danger = z["unit"]
    speed = z["speed"]
    prior = z["prior"]
    cue = z["cue"]
    rate = z["recent"]
    impulse = z["travel"]
    peer = z["peer"]
    pressure = actor(center, enemy)
    foe_adv = actor(advance, enemy)
    alternate = actor(alt, partner)
    partner_adv = actor(advance, partner)
    held = (z["start"][:, -5:] <= 650).sum(1) >= 4
    split = backup(alt)
    steps = backup(cue).astype(bool)
    tag = backup(z["noise"]).astype(bool)
    previous = backup(prior).astype(bool)
    targets = role["move"]
    rank = role["body"]
    # Two distinct defenders specializing in different approaches.
    solo = backup(center)
    away = np.maximum(alt - switch, 0)
    other = backup(away)
    aligned = np.maximum(center * split - (center - advance) * other, -1)

    def assign(a):
        return (a * ct).max(1)

    both = assign(center * split) - assign((center - advance) * other)
    wrong = assign(center * alt) - assign((center - advance) * away)
    edges = mask.any(1)
    score = {}
    base = moved.sum(1)
    score["double"] = base
    for name, factor in dict(
        crowded=solo,
        split=split,
        same=alt,
        uncued=~tag,
        cued=tag,
        heard=steps,
        teammate=~close,
        peer=actor(close, peer),
        self=close,
        front=pressure,
        lead=actor(z["cheap"], enemy),
        pressure=actor(z["cheap"], partner),
        covered=alternate,
        retreat=partner_adv < 0,
        opposing=foe_adv > 0,
        converge=(foe_adv > 0) & (advance > 0),
        separate=advance * partner_adv < 0,
        stable=targets,
        rank=rank,
        itself=held,
        fresh=~held,
        stall=speed < 75,
        slowing=speed < z["prior_speed"],
        younger=mask & ~previous,
        older=mask & previous,
        seen=backup(z["visible"]),
        push=advance > 0,
        spread=split - solo,
    ).items():
        score[name] = base + 0.5 * (moved * factor).sum(1)
    for name, var in dict(
        unit=moved,
        flow=aligned * danger * mask,
        drift=rate * danger * mask,
        reverse=impulse * danger * mask,
        unlinked=rate * danger * ~mask,
        other=rate * danger * backup(backup(prior)),
        early=rate * danger * previous,
        response=rate * danger * tag,
        hear=rate * danger * steps,
        stale=impulse * danger * previous,
        noise=impulse * danger * tag,
        matched=impulse * danger * steps,
        self_response=rate * danger * z["noise"],
        sim=rate * danger * actor(tag, peer),
        CT_shift=danger * switch * mask,
        prior=danger * z["old"] * mask,
    ).items():
        score["add_" + name] = base + 0.5 * var.sum(1)
    score["cross"] = base + 0.08 * both * edges
    score["nonsplit"] = base + 0.08 * wrong * edges
    for key, prob in role.items():
        score["occupy_" + key] = base + 0.075 * (cover(prob) - cover(rank))
        score["actors_" + key] = base + 0.075 * (prob - rank).sum(1)
        if key not in ("move", "role"):
            continue
        score["count_" + key] = base + 0.05 * (prob - (ct * z["at"])).sum(1)
        score["stay_" + key] = base + 0.05 * (cover(prob) - cover(ct * z["at"]))
        score["stay_signed_" + key] = base + 0.075 * ((prob - rank) * mask).sum(1)
        score["other_signed_" + key] = base + 0.075 * ((actor(prob, peer) - actor(rank, peer)) * mask).sum(1)

    def other_side(value):
        return value.reshape(len(value), 2, 5).max(2)[:, 1 - SIDE]

    old = z["home"][:, 0]
    lag_alt = z["remote"][:, 0]
    old_aim = z["hx"][:, -9]
    lag_else = np.exp(-z["alt0"][:, -9] / 850) * z["live"]
    origin = 0.5 * danger * mask
    score["add_flow"] = base + (origin * (center * split - old * backup(lag_alt))).sum(1)

    def test(name, a, b, c=center, d=old, gate=origin):
        score["pair_" + name] = base + (gate * (c * a - d * b)).sum(1)

    def avg(x):
        return (x.reshape(len(x), 2, 5).sum(2)[:, SIDE] - x) / (
            z["live"].reshape(len(x), 2, 5).sum(2)[:, SIDE] - z["live"]
        ).clip(min=1)

    test("average", avg(alt), avg(lag_alt))
    test("enemy", other_side(alt), other_side(lag_alt))
    test("self", alt, lag_alt)
    test("same", backup(center), backup(old))
    test("fixed", split, split)
    test("static", backup(lag_alt), backup(lag_alt))
    test("nearest", actor(alt, partner), actor(lag_alt, partner))
    test("random", actor(alt, peer), actor(lag_alt, peer))
    test("stale", backup(lag_alt), backup(lag_else))
    test("older", backup(lag_alt), backup(lag_else), old, old_aim)
    test("reverse", backup(lag_alt), split)
    test("free", split, backup(lag_alt), gate=0.5 * danger)
    test("own", split, backup(lag_alt), gate=0.5 * danger * close)
    test("actor", split, backup(lag_alt), gate=0.5 * danger * actor(mask, peer))
    test("steps", split, backup(lag_alt), gate=0.5 * danger * steps)
    test("noise", split, backup(lag_alt), gate=0.5 * danger * tag)
    test("partner", split, backup(lag_alt), center, center)
    test("dual", split, backup(lag_alt), gate=danger * mask)
    test("invert", backup(center), backup(old), alt, lag_alt)
    test("T", split, backup(lag_alt), gate=-0.08 * z["T"] * mask.any(1)[:, None])
    test("quarter", split, backup(lag_alt), gate=0.25 * danger * mask)
    score["double25"] = 1.25 * base
    score["double15"] = 1.5 * base
    score["double75"] = 0.75 * base
    # Split the interaction by the identity at the pause vs at -2s.
    valid = (SIDE[:, None] == SIDE) & ~np.eye(10, dtype=bool)

    def partner_id(x):
        return np.where(valid, x[:, None], -1).argmax(2)

    current_best = partner_id(alt)
    past_best = partner_id(lag_alt)
    switched = current_best != past_best
    test("hold", split, actor(lag_alt, current_best))
    test("oldrole", actor(alt, past_best), backup(lag_alt))
    test("new", split, backup(lag_alt), gate=origin * switched)
    test("kept", split, backup(lag_alt), gate=origin * ~switched)
    exposed = actor(close, current_best)
    others = mask & ~exposed
    test("from_rear", split, backup(lag_alt), gate=origin * exposed)
    test("from_third", split, backup(lag_alt), gate=origin * others)
    test("rear_high", split, backup(lag_alt), gate=origin * (split > 0.5))
    test("rear_low", split, backup(lag_alt), gate=origin * (split <= 0.5))
    test("rear_pressure", split, backup(lag_alt), gate=origin * (1 + exposed))
    test("third_pressure", split, backup(lag_alt), gate=origin * (1 + others))
    test("both_toward", split, backup(lag_alt), gate=origin * ((split > backup(lag_alt)) & (center > old)))
    test("strong", split, backup(lag_alt), gate=origin * held)
    test("body", split, backup(lag_alt), gate=origin * (0.5 + targets))
    z["correction"] = score["add_flow"] - base
    z["switch"] = switched
    z["rear"] = current_best
    np.savez(
        OUT / "birchstart-adjust-local.npz",
        r=z["r"],
        delta=-z["correction"],
        double=-base,
        member=-origin * (center * split - old * backup(lag_alt)),
        rear=current_best,
    )
    return score


def win(z, rows):
    f = z["f"]
    score = confidence(z)
    for s, (_tr, te) in z["folds"].items():
        active = te.any(0)
        frame = f[active].reset_index(drop=True)
        y = frame.win.to_numpy()
        for policy in ["clock", "review"]:
            with np.load(OUT / f"zephyrblend-{s}-{policy}-local.npz") as w:
                k = np.searchsorted(w["r"], z["r"][active])
                np.testing.assert_array_equal(w["r"][k], z["r"][active])
                double = w["double"][k]
            with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as w:
                src = w["relay_none"][k]
                base = src @ WIN
                flow = src @ LINK
            pred = {
                name: (base - change[active]).clip(flow[:, 3], 1 - flow[:, 2])
                for name, change in score.items()
                if s == "strict"
                or not any(w in name for w in ("actors_", "occupy_", "stay_", "count_", "signed_", "stable", "rank"))
            }
            np.testing.assert_allclose(double, pred["double"], atol=1e-7)
            tests = [("double", key) for key in pred if key != "double"]
            tests.extend(
                [
                    (v, "add_flow")
                    for v in score
                    if v.startswith("pair_") or v in ("double25", "double15", "split", "retreat")
                ]
            )
            if s == "strict":
                tests.extend(
                    [
                        ("occupy_peer", "occupy_move"),
                        ("occupy_lag", "occupy_move"),
                        ("nonsplit", "cross"),
                        ("add_sim", "add_response"),
                    ]
                )
            tests = [(a, b) for a, b in tests if a in pred and b in pred]
            gain = np.stack([(pred[a] - y) ** 2 - (pred[b] - y) ** 2 for a, b in tests], 1)
            ci, n, up = estimates(frame, gain)
            for j, (ref, name) in enumerate(tests):
                rows.append(
                    dict(
                        mode="win_" + policy,
                        split=s,
                        ref=ref,
                        model=name,
                        label="T_win",
                        n=len(y),
                        events=y.sum(),
                        prior=pred[ref].mean(),
                        post=pred[name].mean(),
                        score=((pred[name] - y) ** 2).mean(),
                        gain=gain[:, j].mean(),
                        low=ci[0, j],
                        high=ci[1, j],
                        series=n,
                        up=up[j],
                    )
                )


def responses(z, rows):
    # 8-9s exposure among CTs near an opponent, 9-10s movement.
    # Choose the rival with the smallest gap at 8.5s or 9s, independent
    # of step availability. No visibility/gun exposure from any T during
    # that window for the hidden-step subset. Earlier movement 7-8s.
    x = z["h"][:, -9:]
    p = x[:, :, :, :3]
    dist = np.linalg.norm(p[:, :, 5:, None] - p[:, :, None, :5], axis=4)
    legal = z["live"][:, 5:, None] & z["live"][:, None, :5]
    near = np.where(legal, dist[:, 5:7].min(1), 1e7)
    i, k = np.where(near.min(2) <= 1100)
    j = near[i, k].argmin(1)
    gap = near[i, k, j]
    ct = k + 5
    hidden = ~(z["seen"][i, 4:7, k].any((1, 2)) | z["fire"][i, 4:6, k].any((1, 2)))
    step = z["step"][i, 4:6, k, j].any(1)
    activity = z["step"][i, 4:6, k].any((1, 2))
    signal = z["fire"][i, 4:6, k].any((1, 2)) | z["seen"][i, 5:7, k].any((1, 2))

    def speed(actor, a, b):
        return np.linalg.norm(p[i, b, actor] - p[i, a, actor], axis=1)

    def heading(actor, target, a, b, when):
        diff = p[i, when, target] - p[i, when, actor]
        angle = np.arctan2(diff[:, 1], diff[:, 0])

        def error(t):
            return np.rad2deg(np.arccos(np.cos(np.deg2rad(x[i, t, actor, 3]) - angle).clip(-1, 1)))

        return error(a) - error(b)

    # Nearest other living CT at 8s, fixed before cue window.
    pair = np.linalg.norm(p[i, 4, 5:] - p[i, 4, ct, None], axis=2)
    valid = z["live"][i, 5:] & (np.arange(5) != k[:, None])
    ally = np.where(valid, pair, np.inf).argmin(1) + 5

    def motion(actor, a, b):
        return z["hx"][i, b - 9, actor] - z["hx"][i, a - 9, actor]

    pre = speed(ct, 2, 4)
    post = speed(ct, 6, 8)
    y = dict(
        turn=heading(ct, j, 6, 8, 6),
        pre_turn=heading(ct, j, 2, 4, 4),
        new_turn=heading(ct, j, 6, 8, 6) - heading(ct, j, 2, 4, 4),
        brake=pre - post,
        approach=motion(ct, 6, 8) - motion(ct, 2, 4),
        support=motion(ally, 6, 8) - motion(ally, 2, 4),
        other_turn=heading(ally, j, 6, 8, 6),
        wrong_turn=heading(ct, z["peer"][i, j], 6, 8, 6),
        win=z["y"]["CT_win"][i],
        hold=z["by_actor"]["stable"][i, ct],
    )
    X = np.c_[
        gap / 260,
        pre / 140,
        speed(j, 2, 4) / 145,
        speed(j, 4, 6) / 145,
        z["hx"][i, -5, ct] / 0.4,
        z["hx"][i, -5, j] / 0.4,
        dist[i, 4, k, j] / 400,
        heading(ct, j, 2, 4, 4) / 55,
        z["equip"][i, ct] / 3500,
        z["equip"][i, j] / 3500,
    ]
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    frame = z["f"].iloc[i].reset_index(drop=True)
    # Ensure a complete exposure control at a similar distance. Pair only
    # within the same replay for paired uncertainty.
    for name, active, none in [
        ("step", step & hidden & z["available"][i], ~activity & hidden & z["available"][i]),
        ("fire_or_sight", signal, ~signal),
    ]:
        pairs = []
        for g in frame.groupby(["series", "demo"]).indices.values():
            a = g[active[g] & valid[g].any(1)]
            b = g[none[g] & valid[g].any(1)]
            if not len(a) or not len(b):
                continue
            cost = cdist(X[a], X[b])
            bad = (cost > 2.5) | (i[a, None] == i[b])
            u, v = linear_sum_assignment(cost + 1000 * bad)
            pairs.extend((a[m], b[l]) for m, l in zip(u, v, strict=True) if not bad[m, l])
        if not pairs:
            continue
        a, b = np.array(pairs).T
        val = np.column_stack(list(y.values())).astype(float)
        dif = val[a] - val[b]
        ci, n, up = estimates(frame.iloc[a], dif)
        for k, label in enumerate(y):
            rows.append(
                dict(
                    mode="reaction",
                    split="strict",
                    ref="matched",
                    model=name,
                    label=label,
                    n=len(a),
                    events=active.sum(),
                    prior=val[b, k].mean(),
                    post=val[a, k].mean(),
                    gain=dif[:, k].mean(),
                    low=ci[0, k],
                    high=ci[1, k],
                    series=n,
                    up=up[k],
                )
            )


def alerts(z, rows):
    names = ["stable", "final", "continuous"]
    for key, prob in z["held"].items():
        a = np.arange(len(prob))
        i = prob.argmax(1)
        p = prob[a, i]
        for threshold in (0.4, 0.6, 0.8):
            flag = p >= threshold
            if flag.sum() < 10:
                continue
            for name in names:
                y = z["by_actor"][name][a, i]
                ci, n, up = estimates(z["f"][flag], y[flag, None].astype(float))
                rows.append(
                    dict(
                        mode="nominee_" + str(threshold),
                        split="strict",
                        ref="top",
                        model=key,
                        label=name,
                        n=flag.sum(),
                        events=y[flag].sum(),
                        prior=p[flag].mean() if name == "stable" else np.nan,
                        post=y[flag].mean(),
                        low=ci[0, 0],
                        high=ci[1, 0],
                        series=n,
                    )
                )


def geography(z, rows):
    f = z["f"]
    y = f.win.to_numpy()
    with np.load(OUT / "zephyrblend-strict-clock-local.npz") as w:
        ix = np.searchsorted(w["r"], z["r"])
        base = w["double"][ix]
    with np.load(OUT / "yarnflow-strict-clock-local.npz") as w:
        law = w["relay_none"][ix] @ LINK
    for k in (1, 2):
        pred = (base - k * z["correction"]).clip(law[:, 3], 1 - law[:, 2])
        for m in sorted(f["map"].unique()):
            mask = f["map"].to_numpy() != m
            gain = (base[mask] - y[mask]) ** 2 - (pred[mask] - y[mask]) ** 2
            ci, n, up = estimates(f[mask], gain[:, None])
            rows.append(
                dict(
                    mode="omit_" + m,
                    split="strict",
                    ref="double",
                    model="add_flow" if k == 1 else "pair_dual",
                    label="T_win",
                    n=mask.sum(),
                    events=y[mask].sum(),
                    gain=gain.mean(),
                    low=ci[0, 0],
                    high=ci[1, 0],
                    series=n,
                    up=up[0],
                )
            )
    for model in ("move", "path", "role"):
        prob = z["held"][model]
        i = prob.argmax(1)
        p = prob.max(1)
        for key in ("stable", "wide", "survived"):
            target = z["by_actor"][key][np.arange(len(i)), i]
            for m in sorted(f["map"].unique()):
                mask = (f["map"].to_numpy() == m) & (p >= 0.8)
                if not mask.any():
                    continue
                rows.append(
                    dict(
                        mode="high_" + m,
                        split="strict",
                        ref="top",
                        model=model,
                        label=key,
                        n=mask.sum(),
                        events=target[mask].sum(),
                        prior=p[mask].mean() if key == "stable" else np.nan,
                        post=target[mask].mean(),
                    )
                )


def main():
    z = sample()
    rows = []
    personal(z, rows)
    win(z, rows)
    responses(z, rows)
    alerts(z, rows)
    geography(z, rows)
    pd.DataFrame(rows).to_csv(OUT / "birchstart.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
