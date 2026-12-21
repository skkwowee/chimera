"""Balsa · all ten players at the first grid point after a gun injury.

Development spectator analysis. Refugegrid's fresh firearm injuries,
eight ticks later if the round continues and both sides are alive.
Include a lethal first hit. Require public deaths and poses to agree
at the pause. Use wall rays, smoke estimates, FOV, flash proxy, motion,
equipment, gunfire and step messages through +8. No pose or cue from
later in the fight enters a feature. Pair geometry includes unobserved
opponents, so this representation is only for spectator review.

The next death is at +1..128 from this pause or before round end.
Ties favor the injured team then the lower slot. Direction targets use
only identifiable opposing killers. Trade means killing the initial
attacker with a gun strictly after that attacker kills the injured
player, with the trader alive through the trade tick. A helper trade
requires these events by the same horizon. Roles are relative to the
injured side. Effect of an action on the round cannot be inferred.
"""

import numpy as np
from cedarview16 import events
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read
from teakbank16 import geometry, stack
from zephyrview16 import angle, eye, gaze, torso

BANK = OUT / "balsabank-local.npz"
TASK = [
    "fire",
    "incoming",
    "outgoing",
    "death",
    "before",
    "hurt",
    "link",
    "trade",
    "survive",
    "lost",
    "later",
    "trapped",
]
OFF = np.array([-32, -16, -8, 0, 8])


def signals(z, ev, e, r, clock):
    shot = np.zeros((len(e), 5, 10), bool)
    sound = np.zeros((len(e), 10, 2, 5), bool)
    when = np.full((len(e), 10), 999)
    dmg = np.full((len(e), 10, 10), 999)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    slot = np.arange(10)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, hp = ev[a:b].T
        lag = tick - clock[k]
        later = (lag > 0) & (lag <= 128)
        fire = (kind == 2) & (gun == 1) & (i >= 0)
        hit = (kind == 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (hp > 0)
        np.minimum.at(when[k], i[fire & later], lag[fire & later])
        pair = hit & later
        np.minimum.at(dmg[k], (i[pair], j[pair]), lag[pair])
        before = (lag <= 0) & (lag > -40)
        shot[k, 4 + np.floor_divide(lag[before & fire] + 7, 8), i[before & fire]] = True
        mask = before & (fire | ((kind == 3) & (i >= 0)))
        src = i[mask]
        t = lag[mask] + 8
        right = np.searchsorted(z["off"], t)
        left = right - 1
        assert (z["off"][right] <= 8).all()
        weight = ((t - z["off"][left]) / (z["off"][right] - z["off"][left]))[:, None, None]
        pos = z["x"][e[k], :, :, :3]
        at = pos[left] * (1 - weight) + pos[right] * weight
        dist = np.linalg.norm(at - at[np.arange(len(t)), src, None], axis=-1)
        active = (src[:, None] != slot) & (dist <= np.where(fire[mask], 2000, 1100)[:, None])
        same = slot // 5 == src[:, None] // 5
        code = slot * 10 + 5 * fire[mask, None] + 4 - (-lag[mask, None] // 8)
        sound[k] = (
            (np.bincount(code[active], minlength=100) > 0) & (np.bincount(code[active & same], minlength=100) == 0)
        ).reshape(10, 2, 5)
    return shot, sound, when, dmg


def sight(d, x, e, r, z):
    name = OUT / "balsabank-rays-local.npz"
    if name.exists():
        with np.load(name) as f:
            np.testing.assert_array_equal(e, f["e"])
            return f["wall"], f["smoke"]
    sec = (z["tick"][e, None] - z["start"][e, None] + OFF) / 64
    row = np.repeat(r, len(OFF))
    xx = x.reshape(-1, 10, 15)
    wall, smoke = rays(d.iloc[row].reset_index(drop=True), xx, sec.ravel())
    wall = wall.reshape(len(r), 5, 10, 10)
    smoke = smoke.reshape(wall.shape)
    np.savez_compressed(name, e=e, wall=wall, smoke=smoke)
    return wall, smoke


def relation(x, wall, smoke, vis, shot, hit, victim):
    # First index is the potential victim, second the opposing shooter.
    n = len(x)

    def views(k):
        p = x[:, k].reshape(-1, 15)
        a, b, f = [fn(p).reshape(n, 10, 3) for fn in (eye, torso, gaze)]
        direction = b[:, :, None, :] - a[:, None, :, :]
        dist = np.linalg.norm(direction, axis=-1)
        err = angle(f[:, None, :, :], direction)
        return dist, err

    dist, err = views(-1)
    prev, old = views(-2)
    row = np.arange(n)[:, None, None]
    slot = np.arange(10)[None, :, None]
    enemy = 5 * (1 - slot // 5) + np.arange(5)[None, None, :]
    forward = (row, slot, enemy)
    back = (row, enemy, slot)
    peek = vis[:, -1].swapaxes(1, 2)
    a = x[:, -1]

    def both(v):
        return v[forward], v[back]

    shape = dist.shape
    recent = np.broadcast_to(shot[:, -2:].any(1)[:, None, :], shape)
    hp = np.broadcast_to(a[:, None, :, 5] / 100, shape)
    focus = hit[:, None, :] & victim[:, :, None]
    p = stack(
        np.exp(-dist[forward] / 700),
        wall[:, -1][back],
        smoke[:, -1][back],
        *both(peek),
        *both(np.exp(-err / 10)),
        *both(np.exp(-err / 3)),
        *both(hp),
        *both(recent),
        *both(focus),
        (wall[:, -1] & ~smoke[:, -1])[back],
        *both((old - err) / 45),
        *both(np.exp(-old / 10)),
        *both(vis[:, -2]),
        (prev[forward] - dist[forward]) / 48,
        vis[:, -3][back],
    )
    return p


def build():
    d = development()[0]
    z = read()
    ev, fall, killer, gun = events(d, z)
    cutoff = z["tick"] + 8
    last = z["x"][:, z["off"].searchsorted(8)]
    live = last[:, :, 5] > 0
    ok = (live == (fall[z["r"]] > cutoff[:, None])).all(1)
    e = np.flatnonzero((z["remaining"] > 8) & ok & live[:, :5].any(1) & live[:, 5:].any(1))
    n = len(e)
    r, i, j = (z[k][e] for k in ("r", "i", "j"))
    clock = cutoff[e]
    x = z["x"][e][:, z["off"].searchsorted(OFF)]
    live = live[e]
    wall, smoke = sight(d, x, e, r, z)
    xx = x.reshape(-1, 10, 15)
    fov = frame(xx, xx[:, :, 10] > 0)[1].reshape(wall.shape)
    slot = np.arange(10)
    cross = slot[:, None] // 5 != slot // 5
    vis = wall & ~smoke & fov & (x[..., 14, None] <= 0) & cross
    shot, sound, when, dmg = signals(z, ev, e, r, clock)
    seen, hidden, moves, space = geometry(x, vis)
    moves[:, 0] /= 2
    sort = (slot + 5 * (j[:, None] // 5)) % 10
    group = np.arange(n)[:, None]
    own = slot // 5 == j[:, None] // 5

    def slots(v):
        return v[group, sort]

    def history(v):
        return slots(v.swapaxes(1, 2)).reshape(n, 10, -1)

    cur = x[:, -1]
    hit = slot == i[:, None]
    victim = slot == j[:, None]
    base = stack(
        cur[..., 5] / 100,
        cur[..., 6] / 100,
        cur[..., 7] / 5000,
        cur[..., 8].clip(0, 30) / 30,
        cur[..., 8] > 0,
        cur[..., 9],
        cur[..., 10],
        cur[..., 11],
        cur[..., 14] > 0,
        hit,
        own,
    )
    sec = (clock - z["start"][e]) / 64
    ago = clock[:, None] - fall[r]
    recent = np.where(ago >= 0, np.exp(-ago.clip(min=0) / 128), 0.0)
    roster = np.c_[j < 5, sec / 90, sec > 60, sec > 85, z["dmg"][e] / 100, z["plant"][e] <= clock]
    for grp in (own, ~own):
        count = (grp & live).sum(1)
        roster = np.c_[roster, count, count == 1, (recent * grp).sum(1)]
    kit = slots(base)
    seed = slots(live)
    resource = (kit[:, :, :9] * seed[:, :, None]).reshape(n, 2, 5, 9).sum(2)
    hp = stack(x[..., 5] / 100, x[..., 14] > 0, x[..., 9], shot, space)
    peer = np.where(seed[:, None, :] & (slot[:, None] // 5 == slot // 5), (slot - slot[:, None] - 1) % 5, 10).argmin(-1)
    edge = relation(x, wall, smoke, vis, shot, hit, victim)
    # Reorder the potential victim. Opposing slots are already local.
    valid = live[:, None, :] & cross
    near = stack(
        victim,
        (wall[:, -1] & valid).sum(2),
        (smoke[:, -1] & wall[:, -1] & valid).sum(2),
        (x[:, -2, :, 5] - cur[..., 5]) / 100,
    )
    data = dict(
        e=e,
        r=r,
        clock=clock,
        side=j < 5,
        sort=sort,
        live=seed,
        peer=peer,
        roster=roster,
        resource=resource,
        base=kit,
        stat=history(hp),
        sight=history(seen),
        hidden=history(hidden),
        motion=history(moves),
        sound=slots(sound).reshape(n, 10, 10),
        near=slots(near),
        path=slots(near[:, :, :0]),
        edge=slots(edge),
        i=i,
        j=j,
        full=seed.all(1),
        victim=slots(victim),
    )
    for name, w in data.items():
        assert np.isfinite(w).all(), name
    # Endpoints only below this line.
    dt = fall[r] - clock[:, None]
    dead = (dt > 0) & (dt <= 128)
    lag = slots(np.where(dead, dt, 999))
    first = lag.argmin(1)
    delay = lag.min(1)
    start = np.where(delay == 999, 20, 2 * first + (delay > 32))
    margin = (dead & ~own).sum(1) - (dead & own).sum(1)
    outcome = np.where(delay == 999, 0, 2 + np.sign(margin))
    won = ((d.win.to_numpy()[r] > 0) == (j < 5)).astype(int)
    first_slot = sort[np.arange(n), first]
    src = killer[r, first_slot]
    label = (delay < 999) & (src >= 0) & (src // 5 != first_slot // 5) & live[np.arange(n), src]
    author = np.where(label, src % 5, -1)
    incoming = dmg.min(1)
    outgoing = dmg.min(2)
    link = np.minimum(dmg[np.arange(n), :, i], dmg[np.arange(n), i, :])
    trade = (
        (killer[r, i, None] == slot)
        & gun[r, i, None]
        & (killer[r, j, None] == i[:, None])
        & (fall[r, j, None] < fall[r, i, None])
        & (dt[np.arange(n), i, None] > 0)
        & (dt[np.arange(n), i, None] <= 128)
        & (fall[r] > fall[r, i, None])
        & own
    )
    assert not (trade & (link == 999)).any()
    targets = slots(
        stack(
            when < 999,
            incoming < 999,
            outgoing < 999,
            dead,
            when <= 32,
            incoming < when,
            link < 999,
            trade,
            trade & ~dead,
            (link < 999) & dead & ~trade,
            (link > 32) & (link < 999),
            dead & (dt < when),
        )
    )
    np.savez(
        BANK,
        **data,
        start=start,
        delay=delay,
        lag=lag,
        outcome=outcome,
        margin=margin,
        won=won,
        targets=targets,
        author=author,
        when=slots(when),
        dmg=dmg,
    )
    print(n, seed.all(1).sum(), np.bincount(outcome), (author >= 0).sum(), trade.sum(), flush=True)


if __name__ == "__main__":
    build()
