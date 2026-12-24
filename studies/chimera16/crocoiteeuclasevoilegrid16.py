"""Directed edges for all surviving opponents at the landmark. Labels never cross into inputs."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasespoolfield16 import bearings, hits
from crocoiteeuclasevoilefuture16 import read, spool, store


def main():
    o = read("data", spool)
    ray = read("ray", spool)
    z = read("future", store)
    ix = z["index"]
    live = o["live"][ix]
    x = o["x"][ix].astype(float)
    u = o["u"][ix]
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    at = live[:, :, None] & live[:, None, :] & enemy
    h, a, b = np.where(at)
    i = ix[h]
    bank = np.full(at.shape, -1)
    bank[h, a, b] = np.arange(len(h))
    reverse = bank[h, b, a]
    assert (reverse >= 0).all()
    pos = x[:, -1, :, 2:5]
    gap = pos[h, b] - pos[h, a]
    dist = np.linalg.norm(gap, axis=-1)
    near = np.exp(-dist / 650)
    d = unit(gap)
    count = live.reshape(-1, 2, 5).sum(2)
    visible = ray["wall"][i, a, b] & ~ray["smoke"][i, a, b]
    avail = (1 - ray["flash"][i, a] / 2).clip(0, 1)
    state = np.c_[
        a >= 5,
        a == u[h],
        b == u[h],
        count[h, a // 5],
        o["age"][i] / 2624,
        x[h, -1, a, 0] / 100,
        o["gear"][i, a],
        near,
        visible,
        avail,
    ]
    alt = rotate(live)
    out = dict(ix=ix, h=h, a=a, b=b, reverse=reverse, state=state)
    for name, p, end in [("now", a, -1), ("old", a, 1), ("swap", alt[h, a], -1), ("pre", a, 0)]:
        aim = axis(x[:, end])[h, p]
        angle = project(aim, bearings(x[:, -1])[h, a, b])
        if name == "now":
            np.testing.assert_allclose(angle, ray["angle"][i, a, b], atol=0.03)
        focus = np.exp(-angle / 15)
        out[name] = np.c_[focus, focus * visible * avail]
        if name != "pre":
            k = 1 if name == "old" else -1
            motion = (x[h, k, p, 2:5] - x[h, k - 1, p, 2:5]) / (96 if k == 1 else 32)
            out[name + "move"] = np.c_[np.linalg.norm(motion, axis=1), (motion * d).sum(1)]
            out[name + "cue"] = np.c_[o["cue"][i, -8:, p].any(1), o["cue"][i, :-8, p].any(1)]

    def help_state(tag):
        g = np.zeros(at.shape)
        g[h, a, b] = out[tag][:, 1]
        ids = np.arange(10)
        return np.c_[
            (g[h, :, b] * (ids != a[:, None])).max(1),
            (g[h, a, :] * (ids != b[:, None])).max(1),
            (g[h, :, a] * (ids != b[:, None])).max(1),
        ]

    for name in ["now", "old", "swap"]:
        out[name + "help"] = help_state(name)
    past, delay = hits(o, i, a, b)
    out["damage"] = past[:, None]
    out["hit"] = delay
    rr, t, actor, victim, gun, kind, _ = events()
    ok = (actor >= 0) & (actor < 10) & (victim >= 0) & (victim < 10) & (kind == 1) & (gun == 1)

    def key(r, p, q, tick):
        return (r.astype(np.int64) * 100 + p * 10 + q) * 10**7 + tick

    pool = np.sort(key(rr, actor, victim, t)[ok])
    now = key(o["r"][i], a, b, o["tick"][i])
    out["kill"] = (np.r_[pool, 10**17][np.searchsorted(pool, now, "right")] - now).clip(max=9999)
    good = (
        z["wall"][h, 1:, a, b]
        & ~z["smoke"][h, 1:, a, b]
        & (z["flash"][h, 1:, a] < 0.3)
        & (z["angle"][h, 1:, a, b] <= 12)
    )
    out["aim"] = np.where(good[:, 1:] & good[:, :-1], z["steps"][2:], 9999).min(1)
    f = read("field", store)
    take = bank[np.searchsorted(ix, f["i"]), f["j"], f["u"]]
    np.testing.assert_array_equal(out["hit"][take], f["sent"])
    np.testing.assert_array_equal(out["aim"][take], f["own12"])
    np.testing.assert_array_equal(out["kill"][take] <= 128, f["trade"] <= 128)
    np.savez(store("grid"), **out)


if __name__ == "__main__":
    main()
