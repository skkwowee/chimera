"""Five frames around a teammate loss for Teak. Development only.

One landmark per eligible death from Ebony at its second pause.
Reorder slots so 0..4 are the fallen player's team. Every living
slot gets the same local feature recipe. Use nothing later than
the pause when building inputs. Keep the other team's resources,
map geometry and responses separate for spectator use. Restrict
helper forecasts to the friendly branch when constructing drills.

Cues are distance-based proxies excluding bins with friendly sound
sources in range from Cedar and Ebony. Sight includes approximate map,
FOV, flash and smoke tests. Temporal features use five samples ending
now, 8 ticks apart. Kinematic changes use the four intervening steps.
The frozen marker and the nine possible lines use only the teammate's
last estimated contact or gaze. No perception or intent is observed.
"""

import numpy as np
from cedarview16 import events
from history16 import OUT, development
from refugegrid16 import read
from zephyrview16 import angle, eye, gaze, torso

BANK = OUT / "teakbank-local.npz"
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


def stack(*v):
    return np.stack(v, -1).astype("f")


def geometry(x, vis):
    shape = x.shape[:-1]
    q = x.reshape(-1, 15)
    p = eye(q).reshape(*shape, 3)
    face = gaze(q).reshape(*shape, 3)
    body = torso(q).reshape(*shape, 3)
    live = x[..., 5] > 0
    valid = live[..., None] & live[..., None, :]
    assert not (vis & ~valid).any()
    cross = np.arange(10) // 5 != np.arange(10)[:, None] // 5
    ally = valid & ~cross & ~np.eye(10, dtype=bool)
    delta = body[..., None, :, :] - p[..., None, :]
    dist = np.linalg.norm(delta, axis=-1)
    err = angle(face[..., None, :], delta)
    ahead = np.exp(-err / 10)
    near = np.exp(-dist / 600)
    sight = stack(
        vis.sum(-1),
        (vis * ahead).max(-1),
        (vis * near).max(-1),
        (vis & (err < 5)).any(-1),
        (vis & (vis.sum(-2)[..., None, :] > 1)).any(-1),
    )
    other = valid & cross
    hidden = stack(
        vis.sum(-2),
        (vis * ahead).max(-2),
        (vis * vis.swapaxes(-1, -2)).sum(-1),
        (other * near).max(-1),
        (other * ahead).max(-1),
        (other * near * ahead).max(-2),
        (other * near * ahead).max(-1),
    )
    diff = np.diff(p, axis=1)
    speed = np.linalg.norm(diff, axis=-1)
    turn = angle(face[:, 1:], face[:, :-1])
    motion = stack(
        speed / 32,
        turn / 45,
        (diff * face[:, :-1]).sum(-1) / 32,
        (diff * face[:, 1:]).sum(-1) / 32,
        np.abs(diff[..., 2]) / 20,
    )
    return sight, hidden, motion, (ally * near).max(-1)


def timeline(ev, r, clock):
    bullet = np.zeros((len(r), 5, 10), bool)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, when, i, _, gun, kind, _ = ev[a:b].T
        delay = clock[k] - when
        shot = (kind == 2) & (gun == 1) & (i >= 0) & (delay >= 0) & (delay < 40)
        bullet[k, 4 - delay[shot] // 8, i[shot]] = True
    return bullet


def build():
    d = development()[0]
    z = read()
    ev, fall, killer, _ = events(d, z)
    with np.load(OUT / "ebonyview-local.npz") as f:
        u = dict(f)
    e, k, a = np.unique(u["e"], return_index=True, return_inverse=True)
    r, clock, j, age, death = (u[name][k] for name in ("r", "clock", "j", "age", "death"))
    n = len(k)
    grid = age[:, None] + np.arange(-32, 1, 8)
    ix = z["off"].searchsorted(grid)
    np.testing.assert_array_equal(z["off"][ix], grid)
    x = z["x"][e[:, None], ix]
    np.testing.assert_array_equal(z["tick"][e] + age, clock)
    live = x[:, -1, :, 5] > 0
    np.testing.assert_array_equal(live, fall[r] > clock[:, None])
    with np.load(OUT / "cedarview-view-local.npz") as f:
        v = f["e"].searchsorted(e)
        np.testing.assert_array_equal(f["e"][v], e)
        sight = f["vis"][v, :3]
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        np.testing.assert_array_equal(f["e"][v], e)
        old = f["heard"][v, :, :, ::-1]
    with np.load(OUT / "ebonyview-scene-local.npz") as f:
        np.testing.assert_array_equal(f["e"], e)
        vis = np.concatenate([sight, f["visible"]], 1)
        sound = np.concatenate([old, f["heard"]], -1)
        when, dmg = f["fire"], f["dmg"]
    bullet = timeline(ev, r, clock)
    seen, hidden, moves, space = geometry(x, vis)
    sort = (np.arange(10) + 5 * (j[:, None] // 5)) % 10
    group = np.arange(n)[:, None]
    own = np.arange(10) // 5 == j[:, None] // 5
    who = u["i"]
    h = who % 5
    assert np.all(live[a, who] & own[a, who])
    assert (live & own).sum() == len(a)
    focal = killer[r, j]
    one = np.arange(10) == focal[:, None]
    assert (one & live & ~own).sum() == n

    def slots(v):
        return v[group, sort]

    def history(v):
        return slots(v.swapaxes(1, 2)).reshape(n, 10, -1)

    def friendly(v):
        b = np.zeros((n, 10, v.shape[-1]), "f")
        b[a, h] = v
        return b

    cur = x[:, -1]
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
        one,
        own,
    )
    sec = (clock - z["start"][e]) / 64
    ago = clock[:, None] - fall[r]
    recent = np.where(ago >= 0, np.exp(-ago.clip(min=0) / 128), 0.0)
    roster = np.c_[j < 5, sec / 90, sec > 60, sec > 85, (clock - death) / 32, (z["plant"][e] <= clock)]
    for grp in (own, ~own):
        count = (grp & live).sum(1)
        roster = np.c_[roster, count, count == 1, (recent * grp).sum(1)]
    kit = slots(base)
    resource = (kit[:, :, :9] * slots(live)[:, :, None]).reshape(n, 2, 5, 9).sum(2)
    history_hp = stack(x[..., 5] / 100, x[..., 14] > 0, x[..., 9], bullet, space)
    with np.load(OUT / "ebonyview-rays-local.npz") as f:
        np.testing.assert_array_equal(f["src"], u["src"])
        lines = f["lanes"]
        aligned = np.exp(-f["angle"] / 12)

    def path(b):
        return np.c_[lines[:, b].mean(1), lines[:, b].any(1), (lines[:, b] * aligned).max(1)]

    near = np.c_[
        u["known"],
        np.exp(-u["gap"] / 500),
        u["error"] / 90,
        np.exp(-u["error"] / 10),
        u["peer_shot"],
        u["peer_hurt"],
        u["peer_dead"],
        path(0),
    ]
    move = np.c_[u["advance"] / 64, u["turn"] / 45, path(1), path(2)]
    motion = history(moves)
    seed = slots(live)
    idx = np.arange(10)
    peer = np.where(seed[:, None, :] & (idx[:, None] // 5 == idx // 5), (idx - idx[:, None] - 1) % 5, 10).argmin(-1)
    assert np.all((seed[group, peer] & (peer // 5 == idx // 5))[seed])
    data = dict(
        e=e,
        r=r,
        clock=clock,
        side=j < 5,
        age=age,
        sort=sort,
        live=seed,
        peer=peer,
        roster=roster,
        resource=resource,
        base=kit,
        stat=history(history_hp),
        sight=history(seen),
        hidden=history(hidden),
        motion=motion,
        sound=slots(sound).reshape(n, 10, 10),
        near=friendly(near),
        path=friendly(move),
        a=a,
        h=h,
    )
    for name, w in data.items():
        assert np.isfinite(w).all(), name
    np.testing.assert_array_equal(~(vis.any(-1) | bullet).any(1)[a, who], u["blind"])
    # All endpoints start strictly after the updated pause.
    end = death + 128
    dt = fall[r] - clock[:, None]
    dead = (dt > 0) & (fall[r] <= end[:, None])
    lag = slots(np.where(dead, dt, 999))
    first = lag.argmin(1)
    delay = lag.min(1)
    start = np.where(delay == 999, 20, 2 * first + (delay > 32))
    margin = (dead & ~own).sum(1) - (dead & own).sum(1)
    outcome = np.where(delay == 999, 0, 2 + np.sign(margin))
    won = u["won"][k].astype(int)
    np.testing.assert_array_equal((d.win.to_numpy()[r] > 0) == (j < 5), won)
    incoming = dmg.min(1)
    outgoing = dmg.min(2)
    per = slots(stack(when < 999, incoming < 999, outgoing < 999, dead, when <= 32, incoming < when))
    targets = np.zeros((n, 10, len(TASK)), "f")
    targets[:, :, :6] = per
    targets[a, h, 6:] = stack(
        u["link"], u["trade"], u["survive"], u["lost"], u["warning"], u["risk"] & (u["fire"] > u["selfdeath"])
    )
    for q, name in enumerate(("react", "incoming", "outgoing", "risk")):
        truth = u[name] if u[name].dtype == bool else u[name] < 999
        np.testing.assert_array_equal(targets[a, h, q], truth)
    np.savez(BANK, **data, start=start, delay=delay, lag=lag, outcome=outcome, margin=margin, won=won, targets=targets)
    print(n, len(a), np.bincount(outcome), np.bincount(start), flush=True)


if __name__ == "__main__":
    build()
