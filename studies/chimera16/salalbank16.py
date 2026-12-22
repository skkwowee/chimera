"""Salal. Three pauses following a fresh opposing firearm injury.

Development only, including injuries lethal on the first tick. Require
a living shooter and at least one surviving teammate of the recipient
at impact, with death times and poses agreeing. No future continuation
condition. Group the injured side first. Use Balsa's smoke, flash, FOV
and approximate hearing conventions. At each update include only poses,
emissions and damage up to that update. Track a first helper firearm
hit on the original shooter through tick 128 after the injury. Earliest
wins, ties to lower slot. Resolve the subsequent fate of the shooter
and trade status at the same deadline. The injured player's own hits
never count as a helper. No identifying information enters the features.
"""

import numpy as np
from cedarview16 import events
from competition16 import degrees
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

FILE = OUT / "salalbank-local.npz"
OFF = np.array([-32, -16, -8, 0, 8, 16])


def signals(z, e, r, ev, order):
    n = len(e)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    bits = np.zeros((n, 6, 10, 6), "f")
    damage = np.full((n, 10), 999)
    for b, (a, k) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, hp = ev[a:k].T
        lag = tick - z["tick"][e[b]]
        fire = (kind == 2) & (gun == 1) & (i >= 0)
        step = (kind == 3) & (i >= 0)
        hit = (kind == 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (hp > 0)
        future = hit & (lag > 0) & (lag <= 128) & (j == z["i"][e[b]]) & (i != z["j"][e[b]])
        np.minimum.at(damage[b], i[future], lag[future])
        before = (lag > -32) & (lag <= 16)
        q = (lag + 31) // 8
        for col, (valid, who) in enumerate([(fire, i), (step, i), (hit, i), (hit, j)]):
            p = before & valid
            bits[b, q[p], who[p], col] = 1
        keep = before & (fire | step)
        if not keep.any():
            continue
        src = i[keep]
        t = lag[keep]
        right = z["off"].searchsorted(t)
        left = right - 1
        alpha = ((t - z["off"][left]) / (z["off"][right] - z["off"][left]))[:, None, None]
        pose = z["x"][e[b], :, :, :3]
        pos = pose[left] * (1 - alpha) + pose[right] * alpha
        dist = np.linalg.norm(pos - pos[np.arange(len(t)), src, None], axis=-1)
        slot = np.arange(10)
        ok = (slot != src[:, None]) & (dist <= np.where(fire[keep, None], 2000, 1100))
        friend = ok & (slot // 5 == src[:, None] // 5)
        idx = q[keep, None] * 20 + 2 * slot + fire[keep, None]
        hits = (np.bincount(idx[ok], minlength=120) > 0) & (np.bincount(idx[friend], minlength=120) == 0)
        bits[b, :, :, 4:] = hits.reshape(6, 10, 2)
    rows = np.arange(n)[:, None]
    return bits.transpose(0, 2, 1, 3)[rows, order], damage[rows, order]


def geometry(d, x, r, times):
    good = (x[..., 5] > 0).any(2)
    xs = x[good]
    ix = np.where(good)[0]
    wall, smoke = rays(d.iloc[r[ix]].reset_index(drop=True), xs, times[good])
    view = frame(xs, xs[..., 10] > 0)[1] & wall & ~smoke & (xs[..., 14, None] <= 0)
    aim = degrees(xs)
    dist = np.linalg.norm(xs[:, :, None, :3] - xs[:, None, :, :3], axis=-1)
    both = xs[..., 5] > 0
    valid = both[:, :, None] & both[:, None, :] & ~np.eye(10, dtype=bool)
    val = np.stack(
        [
            np.exp(-dist / 650),
            wall,
            wall & smoke,
            view,
            np.exp(-aim / 15),
            np.exp(-aim / 4),
            np.exp(-aim / 15) * view,
            np.exp(-dist / 650) * view,
        ],
        3,
    )
    out = np.zeros((*good.shape, 10, 10, 8), "f")
    out[good] = val * valid[..., None]
    return out


def main():
    d = development()[0]
    z = read()
    ev, fall, killer, gun = events(d, z)
    x = z["x"][:, z["off"].searchsorted(OFF)]
    live = x[:, 3, :, 5] > 0
    row = np.arange(len(live))
    slot = np.arange(10)
    friend = (slot // 5 == z["j"][:, None] // 5) & (slot != z["j"][:, None])
    agrees = (live == (fall[z["r"]] > z["tick"][:, None])).all(1)
    e = np.flatnonzero(live[row, z["i"]] & (live & friend).any(1) & agrees)
    x = x[e]
    r, i, j, clock = (z[k][e] for k in ("r", "i", "j", "tick"))
    order = (slot + 5 * (j[:, None] // 5)) % 10
    n = len(e)
    row = np.arange(n)
    times = (clock[:, None] + OFF - z["start"][e, None]) / 64
    b = row[:, None]

    def aligned(v):
        return v[b, order]

    sig, damage = signals(z, e, r, ev, order)
    print("eligible", n, flush=True)
    pos = aligned(x.transpose(0, 2, 1, 3))
    geom = geometry(d, pos.transpose(0, 2, 1, 3), r, times)
    active = pos[..., 5] > 0
    live0 = active[:, :, 3]
    victim = j % 5
    shooter = 5 + i % 5
    ally = live0[:, :5] & (slot[:5] != victim[:, None])
    assert ally.any(1).all() and live0[row, shooter].all()
    dt = aligned(fall[r] - clock[:, None])
    # At an update, the observed death log is authoritative.
    alive = live0[:, :, None] & (dt[:, :, None] > OFF[3:]) & (z["remaining"][e, None, None] > OFF[3:])
    end = np.minimum(z["remaining"][e], 128)
    first = damage[:, :5].min(1)
    name = np.where(first < 999, damage[:, :5].argmin(1), 5)
    assert (ally[row[name < 5], name[name < 5]]).all()
    assert (first[first < 999] <= end[first < 999]).all()
    dead = dt[row, shooter]
    killed = dead <= 128
    src = killer[r, i]
    helped = killed & (src >= 0) & (src != j) & (src // 5 == j // 5) & gun[r, i]
    taken = dt[row, victim]
    lost = (taken >= 0) & (taken <= 128) & (killer[r, j] == i) & gun[r, j]
    traded = helped & lost & (dead > taken) & (fall[r, src] > fall[r, i])
    assert not (helped & (first > dead)).any()
    outcome = np.select([traded, helped, killed], [3, 2, 1], default=0)
    won = ((d.win.to_numpy()[r] > 0) == (j < 5)).astype(int)
    roles = np.stack(
        [slot == victim[:, None], slot == shooter[:, None], np.broadcast_to(slot < 5, (n, 10)), order < 5], 2
    ).astype("f")
    context = np.c_[j < 5, times[:, 3] / 90, z["dmg"][e] / 100, taken == 0].astype("f")
    print("helper by 8,16,32,128", [(first <= k).sum() for k in (8, 16, 32, 128)])
    print("fates", np.bincount(outcome), "ended", np.bincount(np.minimum(end, 16))[-1])
    fields = dict(
        r=r,
        e=e,
        clock=clock,
        i=i,
        j=j,
        order=order,
        hero=victim,
        threat=shooter,
        ally=ally,
        signal=sig,
        pos=pos,
        geom=geom,
        live=live0,
        alive=alive,
        roles=roles,
        context=context,
        first=first,
        name=name,
        dead=dead,
        taken=taken,
        lost=lost,
        outcome=outcome,
        won=won,
        end=end,
        source=src,
        dt=dt,
    )
    if FILE.exists():
        with np.load(FILE) as f:
            for key, v in fields.items():
                np.testing.assert_array_equal(v, f[key])
    else:
        np.savez(FILE, **fields)


if __name__ == "__main__":
    main()
