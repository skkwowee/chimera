"""One landmark at each exact preplant gun kill. No future phase or one-second eligibility gate."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclaseechotrade16 import OUT, ROOT, development, sample
from crocoitefeednet16 import degrees, events

FILE = ROOT / "crocoiteeuclaseflankdata-local.npz"


def labels(z, s, p, v, live):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    valid = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    key = r.astype(np.int64) * 100
    base = z["r"][s].astype(np.int64) * 100
    tick = z["t"][s]
    k = valid & (kind == 1)
    a = (key[k] + dst[k]) * 10**7 + t[k]
    order = np.argsort(a)
    clock = (base + p) * 10**7 + tick
    stream = np.r_[a[order], 10**18]
    j = np.searchsorted(stream, clock, "right")
    lag = stream[j] - clock
    who = np.r_[src[k][order], -1][j]
    reply = (lag[:, None] <= 128) & (v == who[:, None])
    assert np.array_equal(reply.any(1), lag <= 128) and not reply[~live].any()
    k = valid & (((kind == 0) & (hp > 0)) | (kind == 1))

    def delay(i, j):
        stream = np.sort((key[k] + 10 * src[k] + dst[k]) * 10**7 + t[k])
        now = (base[:, None] + 10 * i + j) * 10**7 + tick[:, None]
        return np.r_[stream, 10**18][np.searchsorted(stream, now, "right")] - now

    give = delay(v, p[:, None])
    take = delay(p[:, None], v)
    return reply, lag.clip(max=129), give.clip(max=129), take.clip(max=129)


def main():
    z = sample()
    d = development()[0]
    h = 4
    assert z["off"][h] == z["hs"][h - 1] == 0 and z["off"][2] == -8
    x = z["x"][:, h]
    p = z["p"]
    alive = x[:, :, 5] > 0
    s = np.flatnonzero(alive[np.arange(len(p)), p] & alive[:, :5].any(1) & alive[:, 5:].any(1))
    p = p[s]
    v = 5 * (1 - p[:, None] // 5) + np.arange(5)
    row = np.arange(len(s))[:, None]
    u = p[:, None]
    live = alive[s][row, v]
    y, lag, give, take = labels(z, s, p, v, live)
    assert (z["remaining"][s] >= 0).all()
    print(len(s), len(np.unique(z["r"][s])), live.sum(), y.sum(), (z["remaining"][s] == 0).sum(), flush=True)
    out = dict(
        s=s,
        p=p,
        v=v,
        live=live,
        y=y,
        lag=lag,
        give=give,
        take=take,
        win=d.win.to_numpy()[z["r"][s]].astype(float),
        order=rotate(live)[:, :5],
    )
    for name, i in (("now", 4), ("prev", 2), ("old", 1)):
        a = z["x"][s, i]
        angle = degrees(a)
        dist = np.linalg.norm(a[row, v, :3] - a[row, u, :3], axis=2)
        aim = angle[row, v, u]
        line = z["view"][s, i - 1][row, v, u]
        sight = line & (aim <= 45) & (a[row, v, 14] <= 0)
        out[name] = np.stack([dist, aim, sight, angle[row, u, v], line], 2)
    a = z["x"][s, 4]
    prev = z["x"][s, 2]
    # Hold current geometry fixed and transport the prior view direction.
    fixed = a.copy()
    fixed[:, :, 3:5] = prev[:, :, 3:5]
    bearing = degrees(fixed)[row, v, u]
    own = np.linalg.norm(prev[row, v, :3] - a[row, u, :3], axis=2)
    out.update(bearing=bearing, own=own)
    count = events(z)
    for tag, hi in (("fresh", 0), ("stale", -16)):
        out[tag] = np.stack([count(k, hi - 16, hi)[s] > 0 for k in ("step", "shot", "take", "give")], 2)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
