"""Friendly-only development forecasts at active gunfire pauses.
Primary fixed before scoring. Held Brier gain for dynamic vs state on lead.
Require a regular preplant pause with 10 alive and at least one firearm
discharge by the side in ages 0..31 ticks. One record per active side,
most recent firer then lowest slot is focal. Predict a positive live
count differential at both +3 and +5 seconds. Carry final counts forward
when the round ends earlier. No requirement for an uninterrupted lead.
Fall is negative at both checkpoints. Late and down add at least
64 ticks before the next death. Open and loss mean enemy or friendly
side strictly first to lose a player by +5s, regardless of cause.
Focal_dead refers to that firer dying, assist to a different friendly
player dealing opposing gun HP by +5s without requiring a common target.
Won means round victory. No post-pause selection at the initial forecast.

State uses friendly equipment, HP, recent damage, movement and spacing,
gunfire count, recency, anonymous step occupancy and estimated team
sight. Assume shared telemetry. Dynamic adds focal shot pacing over
32 ticks, aim and speed changes and ally motion toward a fixed point
800 units along the firer's initial horizontal gaze. Weight by helper
range at pause and estimated weapon availability. Lag shifts action
traces earlier by 32 ticks and peer rotates friendly traces cyclically,
holding role weights fixed. Current shot and movement can overlap and
do not establish a response to a particular shot. Solo refers to one
active firer. Fresh adds no focal HP loss over the last half-second.

Exploratory lane adds range and alignment only for rivals in each
friendly player's estimated view. Oldlane uses earlier views. Facing
is a sensitivity using coarse visible model orientation from replay yaw,
not a screen measurement. Previous uses prior observed contacts. Track
adds earlier-to-current visibility and aim. Injury uses incoming damage
timing. All adds lane, injury and track to dynamic without rival facing.
Sight estimates account for static map, scope, nominal field of view,
smoke ellipsoids and flash. Anonymous steps use Marshview. Noise uses
any firearm events in 2000 units with 8Hz interpolated poses, excluding
bins containing a friendly gun event in range including own. No source
identity or location enters predictors. Other substitutes next teammate,
stale previous second, close 1100 radius, common team totals, assigned
focal and alternate next teammate over totals. Exact uses 2-tick vs
8-tick bins. Ordered additionally estimates anonymous timing relative
to the burst. These proxies cannot establish perception or intent.

At +16, +32 and +64 ticks, keep ongoing rounds with all ten alive
through that point. Keep original endpoints. Refit the frozen state
on identical rows. Health adds team HP lost, number injured, maximum
individual loss through update. Includes all damage causes. Guns adds
team shot activity instead. Total adds both. Role adds sequencing
including whether original firer and another teammate both fire.
Peer rotates identities. Recent and early use totals in the respective
halves. Last and first add role in those halves to total. Frequency
adds distinct ticks with any friendly HP loss to health. Freshhp adds
recent tick counts, activity and timing. Reverse time-reverses the HP
sequence. Later_loss and later_fall require at least 64 ticks before
first death after the update. Joint means both firer and another fire
by update, safe refers to no team HP loss. Dose contrasts one vs multiple
damage ticks at +32, over40 includes 40. No causal interpretation.

All clipped ridge refits exclude held teams, map and event altogether.
Forecast and update gains are reference minus model Brier. Other gains
are rate minus mean forecast. Calls take first threshold crossing per
side-round, earliest by absolute row. Lead is median seconds to first
death on hits from decision. Fast and seconds1 count hits within 16
ticks or at least 64 ticks respectively. Possible counts side-rounds
with a positive target at any eligible clock. Intervals resample series
on fixed predictions, pointwise. Printed examples use development row,
focal slot, forecast, screen flag, shot count, remaining ticks to death
(999 less update if absent), signed margins and round victory.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from northview16 import first_call
from rotateroute16 import bootstrap


def extract(d, h):
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    pre = (h[:, -1, :, 5] > 0).all(1) & ~h[:, -1, :, 13].any(1)
    r, side = np.where(pre[:, None] & (counts[:, -1].reshape(-1, 2, 5).sum(2) > 0))
    mates = side[:, None] * 5 + np.arange(5)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    ticks = clock(d)
    start = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        start[ix] = ix.min()
    log = np.load(OUT / "popfire-local.npz")["events"]
    fired = np.zeros((len(r), 5, 128), bool)
    prior_hit = np.zeros_like(fired)
    n = len(r)
    margin = np.zeros((n, 2), int)
    lost = np.full((n, 5), 999)
    helpfire = lost.copy()
    deal = lost.copy()
    hurt = lost.copy()
    first = np.full(n, 999)
    down = first.copy()
    death = first.copy()
    firsthp = first.copy()
    for k, z in enumerate(r):
        a, b = np.searchsorted(log[:, 0], [start[z], start[z] + 1])
        ev = log[a:b]
        dt = ev[:, 1] - ticks[z]
        src, dst, gun, kind, hp = ev[:, 2:].T
        out = (src // 5 == side[k]) & (src >= 0)
        own = (dst // 5 == side[k]) & (dst >= 0)
        shot = out & (kind == 2) & (gun == 1)
        seen = shot & (dt <= 0) & (dt > -128)
        fired[k, src[seen] % 5, -dt[seen]] = True
        hit_before = own & (dt <= 0) & (dt > -128) & (kind == 0) & (hp > 0)
        prior_hit[k, dst[hit_before] % 5, -dt[hit_before]] = True
        later = (dt > 0) & (dt <= 320)
        hit = later & (gun == 1) & (kind == 0) & (hp > 0) & (src >= 0) & (dst >= 0) & (out != own)
        firsthp[k] = dt[hit].min(initial=999)
        for mask, who, arr in [
            (hit & out, src, deal),
            (hit & own, dst, hurt),
            (later & shot, src, helpfire),
            (later & own & (kind == 1), dst, lost),
        ]:
            np.minimum.at(arr[k], who[mask] % 5, dt[mask])
        killed = later & (kind == 1)
        assert (dst[killed] >= 0).all() and np.unique(dst[killed]).size == killed.sum()
        first[k] = dt[killed & ~own].min(initial=999)
        down[k] = dt[killed & own].min(initial=999)
        death[k] = min(first[k], down[k])
        for col, limit in enumerate((192, 320)):
            m = killed & (dt <= limit)
            margin[k, col] = (m & ~own).sum() - (m & own).sum()
    np.testing.assert_array_equal(fired.reshape(n, 5, 4, 32).sum(3)[:, :, ::-1], counts[r[:, None], :, mates])
    age = np.where(fired.any(2), fired.argmax(2), 999)
    focal = age.argmin(1)
    ix = np.arange(n)
    lag = age[ix, focal]
    assert (lag < 32).all()
    order = (focal[:, None] + np.arange(5)) % 5

    def sort(a):
        return a[ix[:, None], order]

    lead = (margin > 0).all(1)
    fall = (margin < 0).all(1)
    won = d.win.to_numpy(int)[r] == (side == 0)
    late = death >= 64
    y = dict(
        lead=lead,
        fall=fall,
        late=lead & late,
        down=fall & late,
        won=won,
        win_lead=lead & won,
        open=first < down,
        loss=down < first,
        focal_dead=sort(lost)[:, 0] <= 320,
        assist=sort(deal)[:, 1:].min(1) <= 320,
    )
    t = dict(
        r=r,
        j=focal + side * 5,
        seq=seq,
        age=lag,
        side=side,
        team=sort(mates),
        fired=sort(fired),
        prior_hit=sort(prior_hit),
        deal=sort(deal),
        hurt=sort(hurt),
        lost=sort(lost),
        shots=sort(helpfire),
        margin=margin,
        first=first,
        down=down,
        death=death,
        firsthp=firsthp,
        full=round_limits(d)[r] >= 320,
    )
    return t, y


def sight(h, t):
    r, team = t["r"], t["team"]
    with np.load(OUT / "pastview-local.npz") as z:
        v = z["possible"][r[:, None], -3:, team]
        v &= np.arange(10) // 5 != t["side"][:, None, None, None]
        flash = z["flash"][r[:, None], -1, team] > 0
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        lookup = np.full((len(h), 10), -1)
        lookup[z["r"], z["j"]] = np.arange(len(z["r"]))
        idx = lookup[r[:, None], team]
        assert (idx >= 0).all()
        pulses = z["bits"][idx].sum(3)
    return v, flash, pulses


def reticle(h, t, visible, delta, armed):
    # Only coordinates of currently potentially visible rivals, not
    # trajectories behind cover or directional sound from a named enemy.
    r, team = t["r"], t["team"]
    pose = h[r[:, None], -1, team]

    def geometry(k, vis):
        a, b, c = np.where(vis)
        eye = h[r[a], k, team[a, b], :3].copy()
        eye[:, 2] += 64 - 18 * h[r[a], k, team[a, b], 11]
        marker = h[r[a], k, c, :3].copy()
        marker[:, 2] += 56 - 16 * h[r[a], k, c, 11]
        diff = marker - eye
        length = np.linalg.norm(diff, axis=1).clip(min=1)
        yaw, pitch = np.deg2rad(h[r[a], k, team[a, b], 3:5]).T
        facing = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        angle = np.rad2deg(np.arccos(np.clip((diff * facing).sum(1) / length, -1, 1)))
        error = np.full(vis.shape, 180.0)
        error[a, b, c] = angle
        near = np.zeros(vis.shape)
        near[a, b, c] = np.exp(-length / 800)
        bearing = np.rad2deg(np.arctan2(-diff[:, 1], -diff[:, 0]))
        orient = np.zeros(vis.shape, bool)
        orient[a, b, c] = abs(wrap(h[r[a], k, c, 3] - bearing)) < 45
        return error, near, orient

    vis = visible[:, :, 2]
    error, near, orient = geometry(-1, vis)
    older, oldrange, oldorient = geometry(-2, visible[:, :, 1])

    def status(err, gap):
        exact = err.min(2)
        center = np.exp(-exact / 10)
        return np.c_[
            center[:, 0],
            center[:, 1:].max(1),
            (exact[:, 0] < 5),
            (exact[:, 1:] < 5).sum(1),
            gap[:, 0].max(1),
            gap[:, 1:].max((1, 2)),
            ((err < 10).sum(1) >= 2).any(1),
        ]

    def role(err, mask):
        home = mask.any(2)
        return np.c_[
            home[:, 0],
            home[:, 1:].sum(1),
            ((err[:, 0] < 10) & ~mask[:, 0]).any(1),
            ((err[:, 1:] < 10) & ~mask[:, 1:]).any((1, 2)),
        ]

    # Own-aligned heading compared with crosshairs of stationary teammates.
    t.update(aligned=error[:, 0].min(1) < 10, exposed=orient[:, 0].any(1), shown=vis.any((1, 2)))
    early = t["age"]
    hit = t["prior_hit"]
    recent = hit[:, :, :32]
    age = np.where(recent.any(2), recent.argmax(2), 999)
    hit_now = age[:, 0] < early
    turn = abs(wrap(pose[:, :, 3] - h[r[:, None], -2, team, 3]))
    active = vis[:, :1] & vis[:, 1:]
    extra = np.c_[
        hit_now,
        (age[:, 0] < 32) & (age[:, 0] > early),
        recent[:, 0].sum(1) / 4,
        (age[:, 1:] < early[:, None]).sum(1),
        hit_now & (delta[:, 0] >= 30),
        (age[:, 0] < 8),
        recent[:, 1:].sum((1, 2)) / 4,
    ]
    both = np.c_[
        active.any((1, 2)),
        (active & armed[:, 1:, None]).any((1, 2)),
        (visible[:, :, 1] & vis).sum((1, 2)),
        (vis & ~visible[:, :, 1]).sum((1, 2)),
        ((error < older) & vis & visible[:, :, 1]).any((1, 2)),
        (turn[:, 0] > 20) & vis[:, 0].any(1),
    ]
    return dict(
        range=status(error, near),
        past=status(older, oldrange),
        turns=both,
        front=role(error, orient),
        oldfront=role(older, oldorient),
        recent=extra,
    )


def acoustic(d, t):
    from groveview16 import clock

    r, team = t["r"], t["team"]
    start = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        start[ix] = ix.min()
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 4] == 1) & (log[:, 5] == 2) & (log[:, 2] >= 0)]
    tick = clock(d)[r]
    source = []
    for i, z in enumerate(r):
        a, b = np.searchsorted(log[:, 0], [start[z], start[z] + 1])
        lag = tick[i] - log[a:b, 1]
        ok = (lag >= 0) & (lag < 128)
        source.append(np.c_[np.full(ok.sum(), i), lag[ok], log[a:b, 2][ok]])
    ix, age, slot = np.vstack(source).T.astype(int)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    k = 16 - age // 8
    fraction = (age % 8)[:, None, None] / 8
    pos = pose[r[ix], k, :, :3] * (1 - fraction) + pose[r[ix], k - 1, :, :3] * fraction
    dist = np.linalg.norm(pos[np.arange(len(ix)), slot, None, :] - pos[np.arange(len(ix))[:, None], team[ix]], axis=2)

    # All agents hear their own shots for discounting only. Anonymous
    # activity in matching bins may be masked by a friendly gunshot.
    def render(limit, bins):
        bits = np.zeros((len(r), 5, 128 // bins), bool)
        friend = np.zeros_like(bits)
        ev, listener = np.where(dist <= limit)
        bits[ix[ev], listener, age[ev] // bins] = True
        same = (slot[ev] // 5) == t["side"][ix[ev]]
        friend[ix[ev[same]], listener[same], age[ev[same]] // bins] = True
        return bits & ~friend

    b = render(2000, 8)
    alt = render(1100, 8)
    narrow = render(2000, 2)

    def cue(array, actor=0, lag=0):
        stride = array.shape[2] // 4
        own = array[:, actor, lag : lag + 2 * stride]
        if stride > 4:
            own = own.reshape(len(r), 8, -1).any(2)
        a, c = own.reshape(-1, 2, 4).sum(2).T
        return np.c_[a > 0, c > 0, a / 4, c / 4]

    def ordered(array):
        burst = t["fired"][:, 0, :32]
        oldest = 31 - burst[:, ::-1].argmax(1)
        latest = t["age"]
        assert (oldest >= latest).all()
        age = np.arange(32)[None, :]
        sound = array[:, 0, :16].repeat(2, axis=1)
        early = (sound & (age > oldest[:, None])).any(1)
        late = (sound & (age < latest[:, None])).any(1)
        middle = (sound & (age > latest[:, None]) & (age < oldest[:, None])).any(1)
        return np.c_[early, late, middle, early & late]

    own = cue(b)
    t.update(noise=own[:, 0] > 0, old_noise=own[:, 1] > 0, narrow=cue(narrow)[:, 0] > 0, when=ordered(narrow))
    return dict(
        noise=own,
        other=cue(b, 1),
        stale=cue(b, lag=8),
        close=cue(alt),
        common=b[:, :, :8].reshape(-1, 5, 2, 4).sum((1, 3)) / 5,
        exact=cue(narrow),
        order=ordered(narrow),
    )


def design(d, h, t):
    r, j, team = t["r"], t["j"], t["team"]
    n = len(r)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r[:, None], :, team]
    assert (pose[..., 5] > 0).all()
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], -1, team]
    visible, flash, pulse = sight(h, t)
    armed = (ready[:, :, 0] >= 4) & (ready[:, :, 1] > 0) & (ready[:, :, 2] == 0) & ~flash
    state = h[r[:, None], -1, team]
    prev = h[r[:, None], -2, team]
    hp = state[:, :, 5]
    gear = state[:, :, 7]
    delta = prev[:, :, 5] - hp
    v = visible.any(-1)
    shared = (visible[:, :1, -1] & visible[:, 1:, -1]).any(-1)
    now = pose[:, :, -1]

    def unit(theta):
        return np.stack([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))], axis=-1)

    def norm(z):
        return np.linalg.norm(z, axis=-1)

    gap = norm(now[:, 1:, :3] - now[:, :1, :3])
    near = np.exp(-gap / 600)

    def align(p, target):
        g = target[:, None] - p[:, :, :2]
        return (g * unit(p[:, :, 3])).sum(2) / norm(g).clip(min=1)

    marker = now[:, 0, :2] + 800 * unit(now[:, 0, 3])
    angle = align(now, marker)[:, 1:]
    shots = t["fired"].reshape(n, 5, 4, 32).sum(3)
    recent = shots[:, :, 0]
    sec = d.seconds.to_numpy()[r] / 100
    shift = norm(state[:, :, :2] - prev[:, :, :2])
    static = np.c_[
        np.ones(n) * 4,
        j < 5,
        sec,
        sec**2,
        gear.mean(1) / 5000,
        gear[:, 0] / 5000,
        hp.mean(1) / 100,
        hp[:, 0] / 100,
        hp.min(1) / 100,
        delta.sum(1) / 100,
        delta[:, 0] / 100,
        (delta > 0).sum(1),
        flash.sum(1),
        armed.sum(1),
        armed[:, 0],
        ready[:, 0, 0] == 4,
        ready[:, 0, 1].clip(0, 30) / 30,
        ready[:, 0, 2],
        (recent > 0).sum(1),
        recent.sum(1) / 5,
        shots[:, :, 1].sum(1) / 5,
        shots[:, :, 2:].sum((1, 2)) / 10,
        t["age"] / 32,
        v[:, :, 2].sum(1),
        v[:, 0, 2],
        v[:, :, 1].sum(1),
        v[:, 0, 1],
        shared.sum(1),
        pulse[:, :, :2].sum((1, 2)) / 5,
        pulse[:, 0, :2].sum(1) / 4,
        near.sum(1),
        near.max(1),
        (near * armed[:, 1:]).sum(1),
        (near * (angle > 0.9)).sum(1),
        angle.max(1),
        shift[:, 0] / 125,
        shift[:, 1:].mean(1) / 125,
    ]

    def dynamics(start, order):
        rows = np.arange(n)[:, None]
        path = pose[rows, order, start : start + 5]
        aim = path[:, 0, 0, :2] + 800 * unit(path[:, 0, 0, 3])
        diff = wrap(np.diff(path[:, :, :, 3], axis=2))
        speed = norm(np.diff(path[:, :, :, :2], axis=2))
        reach = align(path[:, :, -1], aim) - align(path[:, :, 0], aim)
        direction = unit(path[:, 0, 0, 3])
        push = ((path[:, 1:, -1, :2] - path[:, 1:, 0, :2]) * direction[:, None]).sum(2)
        change = norm(path[:, 1:, 0, :2] - aim[:, None]) - norm(path[:, 1:, -1, :2] - aim[:, None])
        a = near * armed[:, 1:]
        support = np.c_[
            (a * reach[:, 1:]).sum(1),
            (a * reach[:, 1:]).max(1),
            (a * push).sum(1) / 125,
            (a * change).max(1) / 125,
            (a * (push > 50)).sum(1),
            (a * (change < -50)).sum(1),
        ]
        movement = np.c_[
            np.abs(diff[:, 0]).sum(1) / 90,
            np.abs(diff[:, 0, -1]) / 45,
            (speed[:, 0, -1] - speed[:, 0, 0]) / 30,
            speed[:, 0, -1] / 30,
            np.abs(path[:, 0, -1, 4] - path[:, 0, 0, 4]) / 30,
        ]
        age = (12 - start) * 8
        pulse = t["fired"][np.arange(n), order[:, 0], age : age + 32]
        y, a = np.where(pulse)
        count = pulse.sum(1)
        length = (31 - pulse.argmax(1) - pulse[:, ::-1].argmax(1)).clip(min=0)
        length[count == 0] = 0
        ii = np.diff(y) == 0
        interval = np.diff(a)[ii]
        close = np.bincount(y[1:][ii], interval <= 8, minlength=n)
        rhythm = np.c_[count / 5, length / 32, close / 4, count == 1, count >= 3, pulse[:, :8].any(1)]
        return support, movement, rhythm

    order = np.broadcast_to(np.arange(5), (n, 5))
    support, move, rhythm = dynamics(12, order)
    lag = dynamics(8, order)
    peer = dynamics(12, np.roll(order, -1, axis=1))
    block = dict(
        state=static,
        support=support,
        move=move,
        rhythm=rhythm,
        earlier=np.column_stack(lag),
        peer=np.column_stack(peer),
    )
    block.update(reticle(h, t, visible, delta, armed))
    block.update(acoustic(d, t))
    offset = 0
    cols = {}
    for name, z in block.items():
        cols[name] = np.arange(offset, offset + z.shape[1])
        offset += z.shape[1]
    specs = dict(
        state=cols["state"],
        dynamic=np.r_[cols["state"], cols["support"], cols["move"], cols["rhythm"]],
        peer=np.r_[cols["state"], cols["peer"]],
        lag=np.r_[cols["state"], cols["earlier"]],
    )
    for k in ["support", "move", "rhythm"]:
        specs[k] = np.r_[cols["state"], cols[k]]
    specs.update(
        lane=np.r_[specs["state"], cols["range"]],
        oldlane=np.r_[specs["state"], cols["past"]],
        injury=np.r_[specs["state"], cols["recent"]],
    )
    for key, extra in [("facing", "front"), ("previous", "oldfront"), ("track", "turns"), ("active", "recent")]:
        specs[key] = np.r_[specs["lane"], cols[extra]]
    specs["all"] = np.r_[specs["dynamic"], cols["range"], cols["recent"], cols["turns"]]
    for name in ["noise", "stale", "other", "close", "common", "exact"]:
        specs[name] = np.r_[specs["state"], cols[name]]
    specs.update(
        ordered=np.r_[specs["exact"], cols["order"]],
        noise_all=np.r_[specs["all"], cols["noise"]],
        assigned=np.r_[specs["common"], cols["noise"]],
        alternate=np.r_[specs["common"], cols["other"]],
    )
    t.update(
        near=gap.min(1),
        screen=v[:, 0, -1],
        hurt_now=delta[:, 0] > 0,
        same=shared.any(1),
        solo=(recent > 0).sum(1) == 1,
        count=recent[:, 0],
        step=pulse[:, 0, :2].sum(1) > 0,
    )
    matrix = np.column_stack(list(block.values())).astype(float) / 2
    assert np.isfinite(matrix).all()
    return matrix, specs


def evaluate(d, t, y, p, rows):
    r = t["r"]
    task = list(y)
    for scope, ok in dict(
        all=r >= 0,
        fresh=t["solo"] & ~t["hurt_now"],
        solo=t["solo"],
        screen=t["screen"],
        unseen=~t["screen"],
        full=t["full"],
    ).items():
        ci = bootstrap(d, r[ok])
        for k, label in enumerate(task):
            if scope != "all" and label not in ("lead", "late", "won"):
                continue
            outcome = y[label][ok]
            err = {name: (value[ok, k] - outcome) ** 2 for name, value in p.items()}
            for name, ref in [
                ("dynamic", "state"),
                ("dynamic", "lag"),
                ("dynamic", "peer"),
                ("move", "state"),
                ("rhythm", "state"),
                ("support", "state"),
                ("lane", "state"),
                ("lane", "oldlane"),
                ("injury", "state"),
                ("facing", "lane"),
                ("facing", "previous"),
                ("track", "lane"),
                ("all", "lane"),
                ("noise", "state"),
                ("noise", "stale"),
                ("noise", "other"),
                ("noise", "close"),
                ("exact", "state"),
                ("ordered", "exact"),
                ("noise_all", "all"),
                ("assigned", "common"),
                ("assigned", "alternate"),
            ]:
                if scope != "all" and name != "dynamic":
                    continue
                if label not in ("lead", "fall", "won", "late") and name not in (
                    "dynamic",
                    "move",
                    "support",
                    "rhythm",
                    "lane",
                    "noise",
                ):
                    continue
                rows.append(
                    dict(
                        test="forecast",
                        scope=scope,
                        task=label,
                        model=name,
                        ref=ref,
                        n=ok.sum(),
                        events=outcome.sum(),
                        rate=outcome.mean(),
                        estimate=p[name][ok, k].mean(),
                        brier=err[name].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )


def updated(d, t, y, x, f, rows, offset):
    # 5v5 at updated landmark, still ongoing. Use only shared friendly
    # firearm and injury events through offset. Freeze +3/+5 endpoints.
    m = (t["death"] > offset) & (round_limits(d)[t["r"]] > offset)
    r, j = t["r"][m], t["j"][m]
    start = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        start[ix] = ix.min()
    log = np.load(OUT / "popfire-local.npz")["events"]
    ticks = clock(d)[r]
    events = np.zeros((len(r), 5, 2, offset))
    for i, z in enumerate(r):
        a, b = np.searchsorted(log[:, 0], [start[z], start[z] + 1])
        event = log[a:b]
        dt = event[:, 1] - ticks[i]
        src, dst, gun, kind, hp = event[:, 2:].T
        recent = (dt >= 1) & (dt <= offset)
        for channel, slot, mask in [(0, src, (kind == 2) & (gun == 1)), (1, dst, (kind == 0) & (hp > 0))]:
            ok = recent & mask & (slot >= 0) & (slot // 5 == j[i] // 5)
            actor = (slot[ok] - j[i]) % 5
            value = 1 if channel == 0 else hp[ok]
            np.add.at(events[i], (actor, channel, dt[ok] - 1), value)
    shots = events[:, :, 0, :]
    loss = events[:, :, 1, :]
    np.testing.assert_array_equal(shots.any(2), t["shots"][m] <= offset)
    assert np.all(t["lost"][m] > offset)

    def totals(shots, loss):
        fire = shots.sum(2)
        damage = loss.sum(2)
        return np.c_[
            fire.sum(1) / 5,
            (fire > 0).sum(1),
            (fire > 0).any(1),
            fire.max(1) / 5,
            damage.sum(1) / 100,
            (damage > 0).sum(1),
            damage.max(1) / 100,
        ]

    def role(shots, loss):
        fired = shots.sum(2) > 0
        hurt = loss.sum(2) > 0
        first = np.where(fired, shots.argmax(2), 999)
        hit = np.where(hurt, loss.argmax(2), 999)
        active = fired[:, 0]
        helper = first[:, 1:].min(1)
        return np.c_[
            active,
            fired[:, 1:].sum(1),
            active & fired[:, 1:].any(1),
            shots[:, 0].sum(1) / 5,
            hurt[:, 0],
            loss[:, 0].sum(1) / 100,
            helper < first[:, 0],
            first[:, 0] < hit[:, 0],
            helper < hit[:, 0],
            (fired & hurt).sum(1),
            (fired & (first < hit)).sum(1),
        ]

    middle = offset // 2
    status = totals(shots, loss)

    def bleeding(loss):
        now = loss.sum(1)
        last = now[:, -8:].sum(1)
        return np.c_[
            last / 100,
            last > 0,
            (now[:, -8:] > 0).sum(1),
            now[:, -4:].sum(1) > 0,
            (now > 0).sum(1),
            np.where(now.any(1), now[:, ::-1].argmax(1) / offset, 1.0),
        ]

    block = dict(
        freshhp=bleeding(loss),
        reverse=bleeding(loss[:, :, ::-1]),
        frozen=x[m][:, f["state"]] * 2,
        total=status,
        role=role(shots, loss),
        peer=role(np.roll(shots, 1, axis=1), np.roll(loss, 1, axis=1)),
        early=totals(shots[:, :, :middle], loss[:, :, :middle]),
        recent=totals(shots[:, :, middle:], loss[:, :, middle:]),
        earlier=role(shots[:, :, :middle], loss[:, :, :middle]),
        later=role(shots[:, :, middle:], loss[:, :, middle:]),
    )
    k = 0
    cols = {}
    for name, v in block.items():
        cols[name] = np.arange(k, k + v.shape[1])
        k += v.shape[1]
    frozen = cols["frozen"]
    total = np.r_[frozen, cols["total"]]
    forms = dict(
        frozen=frozen,
        total=total,
        role=np.r_[total, cols["role"]],
        peer=np.r_[total, cols["peer"]],
        early=np.r_[frozen, cols["early"]],
        recent=np.r_[frozen, cols["recent"]],
        first=np.r_[total, cols["earlier"]],
        last=np.r_[total, cols["later"]],
    )
    forms.update(health=np.r_[frozen, cols["total"][-3:]], guns=np.r_[frozen, cols["total"][:4]])
    forms.update(
        freshhp=np.r_[forms["health"], cols["freshhp"]],
        reverse=np.r_[forms["health"], cols["reverse"]],
        frequency=np.r_[forms["health"], cols["freshhp"][4]],
    )
    z = np.column_stack(list(block.values())).astype(float) / 2
    outcomes = {k: y[k][m] for k in ["lead", "fall", "won", "open", "loss", "focal_dead"]}
    outcomes["later_fall"] = outcomes["fall"] & (t["death"][m] >= offset + 64)
    outcomes["later_loss"] = outcomes["loss"] & (t["death"][m] >= offset + 64)
    p = fit(d, r, z, np.column_stack(list(outcomes.values())), forms)
    ci = bootstrap(d, r)
    for col, (key, label) in enumerate(outcomes.items()):
        err = {name: (v[:, col] - label) ** 2 for name, v in p.items()}
        for name, ref in [
            ("total", "frozen"),
            ("role", "total"),
            ("role", "peer"),
            ("recent", "early"),
            ("last", "first"),
            ("last", "total"),
            ("health", "frozen"),
            ("total", "health"),
            ("guns", "frozen"),
            ("freshhp", "health"),
            ("freshhp", "reverse"),
            ("frequency", "health"),
            ("freshhp", "frequency"),
        ]:
            if key not in ("lead", "fall", "won", "loss") and ref not in ("frozen", "health"):
                continue
            if ref == "frequency" and key not in ("loss", "fall"):
                continue
            rows.append(
                dict(
                    test="update",
                    scope=f"t{offset}",
                    task=key,
                    model=name,
                    ref=ref,
                    n=len(r),
                    events=label.sum(),
                    rate=label.mean(),
                    estimate=p[name][:, col].mean(),
                    brier=err[name].mean(),
                    baseline=err[ref].mean(),
                    **ci(err[ref] - err[name]),
                )
            )
    # Compare distinct damage ticks with health-amount forecasts.
    # Outcome-only descriptive contrasts, no future condition.
    hurt_ticks = (loss.sum(1) > 0).sum(1)
    amount = loss.sum((1, 2))
    if offset == 32:
        for scope, flag in [("all", amount > 0), ("under40", (amount > 0) & (amount < 40)), ("over40", amount >= 40)]:
            for dose, mask in [("single", hurt_ticks == 1), ("multiple", hurt_ticks >= 2)]:
                ix = flag & mask
                if ix.sum() < 8:
                    continue
                out = outcomes["loss"][ix]
                q = p["health"][ix, list(outcomes).index("loss")]
                elapsed = t["death"][m][ix] - offset
                rows.append(
                    dict(
                        test="dose",
                        scope=scope,
                        model=dose,
                        task="loss",
                        n=ix.sum(),
                        events=out.sum(),
                        rate=out.mean(),
                        estimate=q.mean(),
                        lead=np.median(elapsed[out]) / 64 if out.any() else np.nan,
                        fast=((elapsed <= 16) & out).sum(),
                        seconds1=((elapsed >= 64) & out).sum(),
                        **bootstrap(d, r[ix])(out - q),
                    )
                )
    busy = shots.sum(2) > 0
    joint = busy[:, 0] & busy[:, 1:].any(1)
    support = busy[:, 1:].any(1)
    damage = loss.sum((1, 2)) > 0
    for scope, ok in dict(
        joint=joint,
        only_other=support & ~busy[:, 0],
        only_actor=busy[:, 0] & ~support,
        still=~busy.any(1),
        safe_joint=joint & ~damage,
        hit_joint=joint & damage,
        hit_actor=busy[:, 0] & ~support & damage,
        safe_actor=busy[:, 0] & ~support & ~damage,
    ).items():
        if ok.sum() < 15:
            continue
        if offset != 64 and scope not in ("joint", "only_actor"):
            continue
        for col, key in enumerate(["lead", "fall", "won"]):
            out = outcomes[key][ok]
            for name in ["frozen", "total"]:
                q = p[name][ok, col]
                rows.append(
                    dict(
                        test="behavior",
                        scope=f"t{offset}_" + scope,
                        task=key,
                        model=name,
                        n=len(out),
                        events=out.sum(),
                        rate=out.mean(),
                        estimate=q.mean(),
                        **bootstrap(d, r[ok])(out - q),
                    )
                )
    calls(
        d,
        {k: v[m] for k, v in t.items()},
        outcomes,
        p,
        rows,
        offset,
        ["frozen", "total", "health", "freshhp", "frequency"],
    )


def calls(d, t, y, p, rows, offset, names):
    r = t["r"]
    for name in names:
        for key in ["lead", "fall", "late", "later_loss", "loss"]:
            if name in ("freshhp", "frequency") and key != "loss":
                continue
            if key == "loss" and offset == 0:
                continue
            if key not in y:
                continue
            q = p[name][:, list(y).index(key)]
            if offset and key == "lead" and name == "health":
                continue
            for cut in [0.1, 0.2, 0.3] if key not in ("late", "later_loss") else [0.06, 0.1]:
                seq = t["seq"] * 2 + t["side"]
                a = first_call(t, seq, q >= cut, q)
                if len(a) < 15:
                    continue
                h = a[y[key][a]]
                delay = t["death"][h] - offset
                rows.append(
                    dict(
                        test="call",
                        scope=f"t{offset}",
                        task=key,
                        model=name,
                        n=len(a),
                        events=len(h),
                        rate=y[key][a].mean(),
                        estimate=q[a].mean(),
                        cut=cut,
                        seconds1=(delay >= 64).sum(),
                        fast=(delay <= 16).sum(),
                        false=len(a) - len(h),
                        lead=np.median(delay) / 64 if len(h) else np.nan,
                        win=y["won"][a].mean(),
                        rounds=len(np.unique(seq)),
                        possible=len(np.unique(seq[y[key]])),
                        **bootstrap(d, r[a])(y[key][a] - q[a]),
                    )
                )
                if (name == "dynamic" and cut == 0.2 and key == "lead") or (
                    name == "total" and cut == 0.3 and offset == 32 and key == "loss"
                ):
                    for positive in [True, False]:
                        sub = a[y[key][a] == positive]
                        if len(sub) > 0:
                            z = sub[np.argmax(q[sub])]
                            print(
                                name,
                                r[z],
                                t["j"][z],
                                q[z],
                                t["screen"][z],
                                t["count"][z],
                                t["death"][z] - offset,
                                t["margin"][z],
                                y["won"][z],
                            )


def run():
    d, h = development()[:2]
    t, y = extract(d, h)
    x, f = design(d, h, t)
    p = fit(d, t["r"], x, np.column_stack(list(y.values())), f)
    rows = []
    evaluate(d, t, y, p, rows)
    calls(d, t, y, p, rows, 0, ["state", "dynamic", "lag", "all", "noise"])
    for offset in [16, 32, 64]:
        updated(d, t, y, x, f, rows, offset)
    pd.DataFrame(rows).to_csv(OUT / "laurelview.csv", float_format="%.8f", index=False)


if __name__ == "__main__":
    run()
