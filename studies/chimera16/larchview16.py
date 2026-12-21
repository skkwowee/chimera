"""Personal review half a second after a fresh preplant gun injury.

Development only. Use refugegrid episodes with j still alive and preplant
at +32 ticks, including intervening damage. Fill missing historical frames
for surviving players by carrying forward. First means earliest qualifying
cutoff per round with slot tie-break. The replay deck uses absolute ticks,
r as a representative round row, e as refugegrid index, j as focal player,
and i as nearest ally or -1, with gap 9000 for no ally.

Base inputs are own health, armor, equipment, posture, flash flag, clock,
side, public counts, hit history and nearest friendly range. Activity adds
own and friendly gun reports, own steps and kill feed. State includes
potential opposing presence at impact and cutoff plus its disappearance.
Static geometry, smoke ellipsoids, nominal FOV, scope and conservative flash
flag are estimates only. Sensed adds a local anonymous step pulse over ages
0..31 unmatched by friendly activity in the same eight-tick bin. Use
player_sound with nominal 1100-unit radius, interpolating positions only
through cutoff. Missing messages give zeros. Lag uses ages 32..63. No
unseen opponent position, identity or aim in predictors. Assume friendly
telemetry. No evidence of hearing, intent, or benefit from movement.

Move adds displacement and yaw since impact, prior uses preceding movement,
full adds 8 Hz changes. Map uses static rays to 128 sampled nav points near
impact, including forward and reversed displacement. Front and mirror use
points within 35 degrees of initial yaw and its reverse. Closed is fraction
of previous front lines lost. Opened is count gained divided by 128.
Quiet means no death or incoming opposing firearm injury for three seconds
or through earlier round end. Escape adds surviving to +2s and moving >=150
horizontal units from cutoff by then. Risk requires incoming opposing gun
damage within three seconds before any outgoing. Late adds at least one
second before incoming or own discharge. Clear adds unique attacker without
ally gun damage to that attacker in the following second. These labels
measure survival and movement, without a claim of actual disengagement.

Trade refits are restricted to j scoring an opposing kill in ticks 1..32
after impact. Traded means j dies to another opponent after cutoff within
128 ticks of the last such kill. State additionally uses elapsed time since
kill, own travel, turn, backward distance and ally availability. Whole adds
the full half-second step bit, ally substitutes nearest teammate's and lag
uses earlier activity. After restricts to steps strictly after last kill.
Before uses the equal-duration period ending at that kill. Peer uses the
ally after kill. Hidden requires no estimated enemy on screen at cutoff.
Trade score uses whole, unavailable outside kill cases. The audit alone
matches pulse sources against eliminated players or future traders.
Sound refits remove both demos with no recorded step messages from all
folds. No availability flag is an input.

Disjoint takes first eligible opportunity then splits by step. Kill_first
takes the first qualifying call for each rule separately. Lead in seconds
is conditional on success. For trades it runs to death. Clean also requires
no own shot or incoming gun hit before 64 ticks and death at least that far
out. Future fields lag, outgoing, death, fire are relative to cutoff through
three seconds, with 999 for absence. Answer is measured from incoming hit.
Full means three seconds remain. Distance is measured at +2s, -1 if absent.
Trade, future event times, source and endpoint data are labels only.

Ridge refits hold out both teams, map and event. Positive Brier gains favor
the named model. Series bootstrap intervals hold predictions fixed.
Thresholds and subgroup analyses are exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from history16 import OUT, development
from pairpaths16 import graph
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene


def norm(x):
    return np.linalg.norm(x, axis=-1)


def roster(z):
    q = np.flatnonzero((z["x"][np.arange(len(z["r"])), 9, z["j"], 5] > 0) & (z["plant"] > z["tick"] + 32))
    assert z["off"][9] == 32 and z["off"][5] == 0
    n = len(q)
    j = z["j"][q]
    pose = z["x"][q, :10].copy()
    for k in range(1, 9):
        bad = (pose[:, k, :, 5] == 0) & (pose[:, 9, :, 5] > 0)
        pose[:, k][bad] = pose[:, k - 1][bad]
    assert (pose[:, :, :, 5][np.broadcast_to(pose[:, 9:10, :, 5] > 0, pose[:, :, :, 5].shape)] > 0).all()
    a = np.arange(10)
    peers = (pose[:, 9, :, 5] > 0) & (a // 5 == j[:, None] // 5) & (a != j[:, None])
    dist = np.where(peers, norm(pose[:, 9, :, :3] - pose[np.arange(n), 9, j, None, :3]), np.inf)
    i = np.where(peers.any(1), dist.argmin(1), -1)
    return dict(
        e=q, r=z["r"][q], tick=z["tick"][q] + 32, age=np.full(n, 32), i=i, j=j, gap=np.where(i >= 0, dist.min(1), 9000)
    ), pose


def geometric(scene, tree, old, now, past):
    # Uniform sample of hypothetical positions about the impact. No
    # other actor's position or identification needed.
    _, node = tree.query(old[:, :3])
    unique, idx = np.unique(node, return_inverse=True)
    points = []
    for k in unique:
        pool = np.sort(tree.query_ball_point(tree.data[k], 1700))
        points.append(np.random.default_rng(int(k)).choice(pool, 128, replace=len(pool) < 128))
    eyes = tree.data[np.stack(points)[idx]] + [0, 0, 64]
    offset = eyes - old[:, None, :3]
    keep = norm(offset) > 100
    angle = abs(wrap(np.rad2deg(np.arctan2(offset[..., 1], offset[..., 0])) - old[:, None, 3]))

    def torso(actor):
        x = actor[:, :3].copy()
        x[:, 2] += 45 - 14 * actor[:, 11]
        return x

    def line(end):
        dest = np.broadcast_to(end[:, None], eyes.shape).reshape(-1, 3)
        return clear(scene, eyes.reshape(-1, 3), dest).reshape(keep.shape) & keep

    a = torso(old)
    b = torso(now)
    start = line(a)
    current = line(b)
    previous = line(torso(past))

    def project(p, q):
        point = p + (p - q)
        ok = clear(scene, p, point)
        point[~ok] = p[~ok]
        return line(point)

    forward = project(b, a)
    other = project(a, b)

    def detail(select):
        def stats(test):
            return (test & select).sum(1)

        return np.c_[
            stats(start),
            stats(current),
            stats(start & ~current),
            stats(current & ~start),
            stats(previous & ~start),
            stats(start & ~other),
            stats(start & ~forward),
            stats(forward & ~current),
        ]

    return np.stack([detail(keep), detail(angle <= 35), detail(angle >= 145)], axis=1)


def geometry(d, z, t, pose):
    path = OUT / "larchview-field-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(t["e"], f["e"])
            return f["seen"], f["field"]
    r, j = t["r"], t["j"]
    n = len(r)
    s = np.arange(n)
    meta = d.iloc[r].reset_index(drop=True)
    elapsed = (t["tick"] - z["start"][t["e"]]) / 64
    foe = np.arange(10) // 5 != j[:, None] // 5
    mask = []
    for k in [5, 9]:
        x = pose[:, k]
        wall, smoke = rays(meta, x, elapsed - (9 - k) / 8)
        scope = frame(x, x[:, :, 10] > 0)[1]
        mask.append(((wall & ~smoke & scope)[s, j] & foe).any(1) & (x[s, j, 14] <= 0))
    seen = np.column_stack(mask)
    field = np.zeros((n, 3, 8))
    for name, ix in meta.groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        field[ix] = geometric(scene, tree, pose[ix, 5, j[ix]], pose[ix, 9, j[ix]], pose[ix, 1, j[ix]])
        del mesh, scene, tri
    np.savez_compressed(path, field=field, e=t["e"], seen=seen)
    return seen, field


def events(z, t, x):
    log = np.load(OUT / "popfire-local.npz")["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    n = len(t["j"])
    lag = np.full(n, 999)
    outgoing = lag.copy()
    fire = lag.copy()
    death = lag.copy()
    team_reply = lag.copy()
    src = np.full(n, -1)
    shot = np.zeros((n, 2), int)
    teamshot = np.zeros_like(shot)
    step = np.zeros_like(shot, bool)
    ownstep = step.copy()
    targets = np.zeros((n, 2), int)
    last = np.full(n, 64)
    age = last.copy()
    peerstep = np.zeros(n, bool)
    repeat = np.zeros(n, bool)
    for a, (r, cut, j) in enumerate(zip(t["r"], t["tick"], t["j"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, f, g, gun, kind, amount = log[lo:hi].T
        dt = tick - cut
        harm = (kind == 0) & (gun == 1) & (amount > 0) & (f >= 0) & (g >= 0) & (f // 5 != g // 5)
        assert ((dt == -32) & harm & (g == j)).any()
        release = (kind == 2) & (gun == 1) & (f >= 0)
        active = (dt <= 0) & (dt > -64)
        post = active & (dt > -32)
        repeat[a] = (post & harm & (g == j)).any()
        last[a] = -dt[active & harm & (g == j)].max()
        age[a] = -dt[active & release & (f == j)].max(initial=-64)
        for b in [0, 1]:
            use = active & (-dt // 32 == b)
            shot[a, b] = (release & use & (f == j)).sum()
            teamshot[a, b] = (release & use & (f != j) & (f // 5 == j // 5)).sum()
            ownstep[a, b] = ((kind == 3) & use & (f == j)).any()
            # Public kill feed only, never a private outbound hit.
            targets[a, b] = ((kind == 1) & use & (f == j) & (g >= 0) & (g // 5 != j // 5)).sum()
        a0 = np.flatnonzero(active & (kind == 3) & (f >= 0))
        if len(a0):
            stamp = dt[a0] + 32
            k = np.searchsorted(z["off"], stamp)
            assert (k <= 9).all() and k.min() >= 1
            w = ((stamp - z["off"][k - 1]) / (z["off"][k] - z["off"][k - 1]))[:, None, None]
            xyz = (1 - w) * x[a, k - 1, :, :3] + w * x[a, k, :, :3]
            near = (f[a0] != j) & (norm(xyz[:, j] - xyz[np.arange(len(k)), f[a0]]) <= 1100)
            bin = -dt[a0] // 8
            known = near & (f[a0] // 5 == j // 5)
            pulse = np.bincount(bin[near], minlength=8) > 0
            match = np.bincount(bin[known], minlength=8) > 0
            step[a] = (pulse & ~match).reshape(2, 4).any(1)
            ally = t["i"][a]
            if ally >= 0:
                hear = (f[a0] != ally) & (norm(xyz[:, ally] - xyz[np.arange(len(k)), f[a0]]) <= 1100)
                pulse = np.bincount(bin[hear], minlength=8) > 0
                other = hear & (f[a0] // 5 == ally // 5)
                match = np.bincount(bin[other], minlength=8) > 0
                peerstep[a] = (pulse & ~match)[:4].any()
        later = (dt >= 1) & (dt <= 192)
        for val, mask in [
            (lag, harm & (g == j)),
            (outgoing, harm & (f == j)),
            (death, (kind == 1) & (g == j)),
            (fire, release & (f == j)),
        ]:
            val[a] = dt[later & mask].min(initial=999)
        if lag[a] <= 192:
            names = np.unique(f[harm & (g == j) & (dt == lag[a])])
            if len(names) == 1:
                src[a] = names[0]
                help = harm & (f != j) & (f // 5 == j // 5) & (g == src[a]) & (dt > lag[a]) & (dt <= lag[a] + 64)
                team_reply[a] = (dt[help] - lag[a]).min(initial=999)
    t.update(
        ally_step=peerstep,
        shot=shot[:, 0] > 0,
        old_shot=shot[:, 1] > 0,
        step=step[:, 0],
        old_step=step[:, 1],
        repeat=repeat,
        kill=targets[:, 0] > 0,
    )
    return dict(shot=shot, team=teamshot, ownstep=ownstep, targets=targets, last=last, age=age), dict(
        lag=lag, death=death, outgoing=outgoing, fire=fire, answer=team_reply, src=src
    )


def targets(z, t, u):
    lag, death, outgoing, fire = [u[key] for key in ["lag", "death", "outgoing", "fire"]]
    after = z["x"][t["e"], np.searchsorted(z["off"], 160), t["j"]]
    current = z["x"][t["e"], 9, t["j"]]
    distance = norm(after[:, :2] - current[:, :2])
    moved = (after[:, 5] > 0) & (distance >= 150)
    quiet = (lag > 192) & (death > 192)
    risk = (lag <= 192) & (lag < outgoing)
    late = risk & (lag >= 64) & (fire >= 64)
    u.update(distance=np.where(after[:, 5] > 0, distance, -1), full=z["remaining"][t["e"]] >= 224)
    return dict(
        escape=quiet & moved,
        quiet=quiet,
        risk=risk,
        late=late,
        clear=late & (u["answer"] > 64) & (u["src"] >= 0),
        early=lag < 64,
        lethal=death <= 192,
        fire=fire < 64,
        first=(outgoing <= 192) & (outgoing < lag),
    )


def design(d, z, t, x, c):
    j = t["j"]
    n = len(j)
    s = np.arange(n)
    screen, field = geometry(d, z, t, x)
    own = x[s, :, j]
    now = own[:, 9]
    before = own[:, 5]
    pre = own[:, 1]
    hp = now[:, 5]
    gap = t["gap"]
    alive = x[:, 9, :, 5] > 0
    count = (alive & (j[:, None] // 5 == np.arange(10) // 5)).sum(1)
    opp = alive.sum(1) - count
    sec = (t["tick"] - z["start"][t["e"]]) / 64

    def motion(a, b):
        speed = b[:, :2] - a[:, :2]
        yaw = np.deg2rad(a[:, 3])
        along = speed[:, 0] * np.cos(yaw) + speed[:, 1] * np.sin(yaw)
        side = -speed[:, 0] * np.sin(yaw) + speed[:, 1] * np.cos(yaw)
        diff = wrap(b[:, 3] - a[:, 3])
        return np.c_[
            norm(speed) / 125,
            -along / 125,
            abs(side) / 125,
            abs(diff) / 90,
            norm(speed) < 15,
            norm(speed) > 65,
            along < -25,
            abs(side) > 35,
            (side * diff) < 0,
        ]

    flow = motion(before, now)
    prior = motion(pre, before)
    speed = norm(np.diff(own[:, 5:10, :2], axis=1))
    turn = abs(wrap(np.diff(own[:, 5:10, 3], axis=1)))
    recent = np.c_[speed / 32, turn / 45, (speed[:, 0] - speed[:, -1]) / 32, speed[:, -1] < 5, speed[:, -1] > 25]
    t.update(
        hp=hp,
        loss=own[:, 4, 5] - hp,
        seen=screen[:, 1],
        old_seen=screen[:, 0],
        turn=flow[:, 3] * 90,
        travel=flow[:, 0] * 125,
        back=flow[:, 1] * 125,
        closed=field[:, 1, 2] / np.maximum(1, field[:, 1, 0]),
        opened=field[:, 1, 3] / 128,
        lines=field[:, 1, 0],
        seconds=sec,
        team=count,
    )

    def corridor(b):
        num = field[:, b]
        return np.c_[
            num / 24,
            num[:, 0] > 0,
            num[:, 1] > 0,
            num[:, 2] > 0,
            num[:, 3] > 0,
            num[:, 2] / np.maximum(num[:, 0], 1),
            (num[:, 0] > 0) & (num[:, 1] == 0),
        ]

    base = np.c_[
        np.ones(n) * 4,
        sec / 100,
        sec > 80,
        j < 5,
        hp / 100,
        hp < 30,
        now[:, 6] / 100,
        now[:, 7] / 5000,
        now[:, 8].clip(0, 30) / 30,
        now[:, 9:12],
        now[:, 14] > 0,
        count,
        opp,
        count == 1,
        opp == 1,
        t["loss"] / 100,
        t["repeat"],
        c["last"] / 32,
        np.exp(-gap / 500),
    ]
    activity = np.c_[
        c["shot"].clip(0, 6) / 6, c["shot"] > 0, c["age"] / 64, c["team"].clip(0, 8) / 8, c["targets"] > 0, c["ownstep"]
    ]
    view = np.c_[screen, screen[:, 0] & ~screen[:, 1]]

    def cues(a):
        return np.c_[a, a & t["seen"], a & t["shot"], a & t["repeat"]]

    blocks = dict(
        base=base,
        activity=activity,
        view=view,
        actual=cues(t["step"]),
        past=cues(t["old_step"]),
        motion=flow,
        prior=prior,
        recent=recent,
        allray=corridor(0),
        front=corridor(1),
        mirror=corridor(2),
    )
    active = ["base", "activity"]
    state = active + ["view"]
    sensed = state + ["actual"]
    movement = sensed + ["motion"]
    full = movement + ["recent"]
    plans = dict(
        base=["base"],
        active=active,
        state=state,
        sensed=sensed,
        lag=state + ["past"],
        move=movement,
        prior=sensed + ["prior"],
        full=full,
        map=full + ["allray"],
        front=full + ["allray", "front"],
        mirror=full + ["allray", "mirror"],
    )
    cols = {}
    m = 0
    for key, block in blocks.items():
        cols[key] = np.arange(m, m + block.shape[1])
        m += block.shape[1]
    arr = np.column_stack(list(blocks.values()))
    assert np.isfinite(arr).all()
    return arr, {key: np.concatenate([cols[b] for b in a]) for key, a in plans.items()}


def first(t, mask):
    k = np.flatnonzero(mask)
    a = k[np.lexsort((t["j"][k], t["tick"][k], t["r"][k]))]
    return a[np.unique(t["r"][a], return_index=True)[1]]


def trades(d, z, t, pose, u, x, forms, rows):
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(t["r"])
    age = np.full(n, -1)
    traded = np.zeros(n, bool)
    steps = np.zeros((n, 4), bool)
    origins = np.zeros((n, 3), bool)
    r = t["r"]
    k = np.flatnonzero(t["kill"])
    for a in k:
        j = t["j"][a]
        i = t["i"][a]
        lo, hi = np.searchsorted(log[:, 0], [r[a], r[a] + 1])
        _, clock, f, g, gun, kind, _ = log[lo:hi].T
        dt = clock - t["tick"][a]
        prior = (kind == 1) & (f == j) & (g >= 0) & (g // 5 != j // 5) & (dt > -32) & (dt <= 0)
        age[a] = -dt[prior].max()
        victims = g[prior & (dt == -age[a])]
        kill = (kind == 1) & (f >= 0) & (g == j) & (f // 5 != j // 5) & ~np.isin(f, victims)
        traded[a] = np.any(kill & (dt > 0) & (dt <= 128 - age[a]))
        use = np.flatnonzero((kind == 3) & (f >= 0) & (dt <= 0) & (dt > -max(32, 2 * age[a])))
        if not len(use):
            continue
        when = dt[use] + 32
        hi = np.searchsorted(z["off"], when)
        lo = hi - 1
        assert (lo >= 0).all() and (hi <= 9).all()
        frac = ((when - z["off"][lo]) / (z["off"][hi] - z["off"][lo]))[:, None, None]
        pos = pose[a, lo, :, :3] * (1 - frac) + pose[a, hi, :, :3] * frac
        for col, listener in enumerate([j, i]):
            if listener < 0:
                continue
            source = f[use]
            dist = norm(pos[:, listener] - pos[np.arange(len(use)), source])
            heard = (dist <= 1100) & (source != listener)
            # Source audit only. No source identities enter a model.
            if listener == j:
                whole = heard & (dt[use] > -32)
                bins = -dt[use] // 8
                peers = whole & (source // 5 == j // 5)
                discount = np.bincount(bins[peers], minlength=8) > 0
                retained = whole & ~discount[bins]
                assert retained.any() == t["step"][a]
                names = source[retained]
                traders = f[kill & (dt > 0) & (dt <= 128 - age[a])]
                origins[a] = (
                    np.isin(names, victims).any(),
                    np.isin(names, victims).all() and len(names) > 0,
                    np.isin(names, traders).any(),
                )
            for offset in [0, 1]:
                lag = -dt[use] - offset * age[a]
                present = (lag >= 0) & (lag < age[a]) & heard
                friend = present & (source // 5 == listener // 5)
                seen = np.bincount(lag[present] // 8, minlength=4) > 0
                own = np.bincount(lag[friend] // 8, minlength=4) > 0
                steps[a, col * 2 + offset] = (seen & ~own).any()
    assert np.all(~traded | (u["death"] + age <= 128))
    t.update(kill_age=age, after_step=steps[:, 0], before_step=steps[:, 1], peer_step=steps[:, 2])
    u.update(traded=traded)
    x0 = np.c_[
        x[k][:, forms["state"]],
        age[k] / 32,
        t["travel"][k] / 125,
        t["turn"][k] / 90,
        t["back"][k] / 100,
        t["i"][k] >= 0,
    ]
    np.testing.assert_array_equal(x[k][:, forms["state"][-3:-1]], np.c_[t["old_seen"][k], t["seen"][k]])
    m = x0.shape[1]
    data = np.c_[x0, steps[k], t["step"][k], t["ally_step"][k], t["old_step"][k]]
    cols = dict(state=np.arange(m))
    for name, offset in [("after", 0), ("before", 1), ("peer", 2), ("whole", 4), ("ally", 5), ("lag", 6)]:
        cols[name] = np.r_[cols["state"], m + offset]
    cols["pair"] = np.arange(m + 2)

    y = dict(
        traded=traded,
        slow_trade=traded & (u["death"] >= 32),
        new_hit=u["lag"] <= 128 - age,
        after_hit=(u["lag"] <= 128 - age) & (u["lag"] >= 32),
    )
    p = fit(d, r[k], data / 2, np.column_stack(list(y.values()))[k], cols)
    t["trade_score"] = np.full(n, np.nan)
    t["trade_score"][k] = p["whole"][:, 0]
    unobserved = ~t["seen"]
    for scope, use in dict(
        all=t["kill"], hidden=unobserved, window=unobserved & (age >= 8), peer=unobserved & (t["i"] >= 0)
    ).items():
        sub = use[k]
        ids = k[sub]
        ci = bootstrap(d, r[ids])
        for col, (task, target) in enumerate(y.items()):
            err = {name: (prob[sub, col] - target[ids]) ** 2 for name, prob in p.items()}
            for name, ref in [
                ("whole", "state"),
                ("whole", "ally"),
                ("whole", "lag"),
                ("after", "state"),
                ("after", "before"),
                ("after", "peer"),
                ("after", "whole"),
                ("pair", "whole"),
            ]:
                rows.append(
                    dict(
                        score="kill_brier",
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(ids),
                        rate=target[ids].mean(),
                        estimate=p[name][sub, col].mean(),
                        loss=err[name].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )
        for name, eligible in dict(
            all=age >= 0,
            positive=t["step"],
            negative=~t["step"],
            post=steps[:, 0],
            none=~steps[:, 0],
            unique=steps[:, 0] & ~steps[:, 1],
            only_before=~steps[:, 0] & steps[:, 1],
            before=steps[:, 1],
            helper=steps[:, 2],
            score30=t["trade_score"] >= 0.30,
            score50=t["trade_score"] >= 0.50,
        ).items():
            index = first(t, use & t["kill"] & eligible)
            if len(index) < 20:
                continue
            ok = traded[index]
            lag = u["death"][index][ok]
            rows.append(
                dict(
                    score="kill_first",
                    scope=scope,
                    task="traded",
                    model=name,
                    n=len(index),
                    opportunity=np.unique(r[ids]).size,
                    rate=ok.mean(),
                    estimate=t["trade_score"][index].mean(),
                    correct=ok.sum(),
                    false=(~ok).sum(),
                    delayed=(lag >= 64).sum(),
                    half=(lag >= 32).sum(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    clean=((u["fire"][index] >= 64) & ok & (u["lag"][index] >= 64) & (u["death"][index] >= 64)).sum(),
                    nofire=((u["fire"][index] >= 32) & ok & (u["death"][index] >= 32)).sum(),
                    **bootstrap(d, r[index])(ok.astype(float)),
                )
            )

    for scope, use in dict(all=t["kill"], hidden=t["kill"] & unobserved).items():
        ids = first(t, use)
        for outcome in ["all", "traded", "no_trade"]:
            mask = t["step"][ids]
            if outcome != "all":
                mask &= traded[ids] if outcome == "traded" else ~traded[ids]
            b = ids[mask]
            rows.append(
                dict(
                    score="audit",
                    scope=scope,
                    task=outcome,
                    n=len(b),
                    victim=origins[b, 0].sum(),
                    victim_only=origins[b, 1].sum(),
                    trader=origins[b, 2].sum(),
                )
            )
    # Sensitivity only. Remove entire demos lacking step messages and
    # refit on that subset, without ever using availability as a feature.
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    sound = np.isin(demo, demo[log[log[:, 5] == 3, 0]])
    assert len(np.unique(demo[~sound])) == 2
    active = sound[r[k]]
    keep = k[active]
    p2 = fit(d, r[keep], data[active] / 2, traded[keep, None], cols)
    for scope, mask in dict(all=age >= 0, hidden=unobserved).items():
        all_ids = keep[mask[keep]]
        unique = first(t, t["kill"] & mask & sound[r])
        for level, ids in dict(repeated=all_ids, first=unique).items():
            select = np.searchsorted(keep, ids)
            ci = bootstrap(d, r[ids])
            err = {key: (scores[select, 0] - traded[ids]) ** 2 for key, scores in p2.items()}
            for ref in ["state", "ally", "lag"]:
                rows.append(
                    dict(
                        score="sound_refit",
                        task=level,
                        scope=scope,
                        model="whole",
                        ref=ref,
                        n=len(ids),
                        loss=err["whole"].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err["whole"]),
                    )
                )
            for flag in [True, False]:
                sub = ids[t["step"][ids] == flag]
                ok = traded[sub]
                rows.append(
                    dict(
                        score="sound_rate",
                        scope=scope,
                        task=level,
                        model="step",
                        ref=str(flag),
                        n=len(sub),
                        correct=ok.sum(),
                        rate=ok.mean(),
                        **bootstrap(d, r[sub])(ok.astype(float)),
                    )
                )
    # First eligible within each scope, then compare cue groups on
    # disjoint rounds. Keep the full denominator for probability scores.
    for tag, mask in dict(all=age >= 0, hidden=unobserved, peers=unobserved & (t["i"] >= 0)).items():
        a = first(t, t["kill"] & mask)
        for task, flag in dict(step=t["step"], after=steps[:, 0], previous=t["old_step"], ally=t["ally_step"]).items():
            for level in [True, False]:
                b = a[flag[a] == level]
                ok = traded[b]
                lead = u["death"][b][ok]
                rows.append(
                    dict(
                        score="disjoint",
                        scope=tag,
                        model=task,
                        ref=str(level),
                        n=len(b),
                        rate=ok.mean(),
                        estimate=t["trade_score"][b].mean(),
                        correct=ok.sum(),
                        false=(~ok).sum(),
                        lead=np.median(lead) / 64 if len(lead) else np.nan,
                        clean=((u["fire"][b] >= 64) & ok & (u["lag"][b] >= 64) & (u["death"][b] >= 64)).sum(),
                        delayed=(lead >= 64).sum(),
                        half=(lead >= 32).sum(),
                        **bootstrap(d, r[b])(ok.astype(float)),
                    )
                )
        ci = bootstrap(d, r[a])
        for model in ["state", "ally", "lag"]:
            take = np.searchsorted(k, a)
            err = (p["whole"][take, 0] - traded[a]) ** 2
            other = (p[model][take, 0] - traded[a]) ** 2
            rows.append(
                dict(
                    score="disjoint_brier",
                    scope=tag,
                    model="whole",
                    ref=model,
                    n=len(a),
                    loss=err.mean(),
                    baseline=other.mean(),
                    **ci(other - err),
                )
            )


def report(d, t, u, y, p, rows):
    n = len(t["r"])
    r = t["r"]
    for key, levels in dict(
        quiet=[0.65, 0.75, 0.8, 0.9],
        escape=[0.4, 0.5],
        risk=[0.4, 0.5, 0.6],
        late=[0.05, 0.1, 0.15],
        clear=[0.05, 0.1, 0.15],
        lethal=[0.4, 0.5, 0.6],
    ).items():
        for cutoff in levels:
            k = first(t, p[key] >= cutoff)
            if len(k) < 20:
                continue
            target = y[key][k]
            lag = u["death" if key == "lethal" else "lag"][k][target]
            if key in ["quiet", "escape"]:
                lag = lag[:0]
            rows.append(
                dict(
                    score="first",
                    task=key,
                    threshold=cutoff,
                    n=len(k),
                    opportunity=len(np.unique(r)),
                    rate=target.mean(),
                    estimate=p[key][k].mean(),
                    correct=target.sum(),
                    false=(~target).sum(),
                    full=u["full"][k].sum(),
                    full_correct=(target & u["full"][k]).sum(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    delayed=(lag >= 64).sum(),
                    half=(lag >= 32).sum(),
                    late=y["late"][k].sum(),
                    early=y["early"][k].sum(),
                    clear=y["clear"][k].sum(),
                    **bootstrap(d, r[k])(target.astype(float)),
                )
            )
    lost = t["old_seen"] & ~t["seen"]
    closed = (t["lines"] > 0) & (t["closed"] >= 0.75)
    for name, mask in dict(
        all=np.ones(n, bool),
        held=t["old_seen"] & t["seen"],
        lost=lost,
        stable=lost & (t["turn"] < 15),
        pivot=lost & (t["turn"] >= 30),
        kill=lost & t["kill"],
        broke=lost & ~t["kill"],
        retreat=t["back"] >= 25,
        closed=closed,
        open=(t["lines"] > 0) & (t["closed"] < 0.25),
        step=t["step"],
        after=lost & t["step"],
        silent=lost & ~t["step"],
    ).items():
        for task in ["quiet", "escape", "late", "risk"]:
            b = first(t, mask)
            positive = y[task][b]
            rows.append(
                dict(
                    score="review",
                    scope=name,
                    task=task,
                    n=len(b),
                    rate=positive.mean(),
                    estimate=p[task][b].mean(),
                    correct=positive.sum(),
                    false=(~positive).sum(),
                    **bootstrap(d, r[b])(positive.astype(float)),
                )
            )


def run():
    d = development()[0]
    z = read()
    t, pose = roster(z)
    c, u = events(z, t, pose)
    y = targets(z, t, u)
    x, forms = design(d, z, t, pose, c)
    r = t["r"]
    p = fit(d, r, x / 2, np.column_stack(list(y.values())), forms)
    forecasts = {key: p["full"][:, k] for k, key in enumerate(y)}
    for key in ["state", "sensed", "move", "front"]:
        for label in ["escape", "quiet", "risk", "late"]:
            forecasts[label + "_" + key] = p[key][:, list(y).index(label)]
    rows = []
    trades(d, z, t, pose, u, x, forms, rows)
    report(d, t, u, y, forecasts, rows)
    np.savez_compressed(
        OUT / "larchview-local.npz", **t, **u, **{key: v for key, v in forecasts.items() if key != "fire"}
    )
    ci = bootstrap(d, r)
    for k, (key, label) in enumerate(y.items()):
        err = {model: (score[:, k] - label) ** 2 for model, score in p.items()}
        for name, ref in [
            ("active", "base"),
            ("state", "active"),
            ("sensed", "state"),
            ("sensed", "lag"),
            ("move", "sensed"),
            ("move", "prior"),
            ("full", "move"),
            ("full", "sensed"),
            ("map", "full"),
            ("front", "map"),
            ("front", "mirror"),
            ("front", "full"),
        ]:
            rows.append(
                dict(
                    score="brier",
                    task=key,
                    model=name,
                    ref=ref,
                    n=len(r),
                    rate=label.mean(),
                    estimate=p[name][:, k].mean(),
                    loss=err[name].mean(),
                    baseline=err[ref].mean(),
                    **ci(err[ref] - err[name]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "larchview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    run()
