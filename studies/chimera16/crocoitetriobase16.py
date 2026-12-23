"""All 50 opposing pairs and four possible returners per pair.
Slots index the demo only. The prediction clock precedes every label."""

import numpy as np
from crocoitecontestscore16 import OUT
from crocoiteonairpair16 import degrees, events

K = np.repeat(np.arange(10), 5)
V = (1 - K // 5) * 5 + np.tile(np.arange(5), 10)
R = (V // 5)[:, None] * 5 + (V[:, None] + np.arange(1, 5)) % 5
RETURN = R * 5 + K[:, None] % 5


def labels(z, a):
    s, h, w, k, b, path, lag = [a[t] for t in ("s", "h", "who", "killer", "back", "path", "first")]
    now = z["t"][s] + h
    with np.load(OUT / "popfire-local.npz") as f:
        rr, tm, sh, vic, gun, kind, _ = f["events"].T
    ok = (kind == 1) & (gun == 1) & (sh >= 0) & (vic >= 0) & (sh // 5 != vic // 5)
    keys = (100 * rr[ok].astype(np.int64) + 10 * sh[ok] + vic[ok]) * 10**7 + tm[ok]
    truth = (100 * z["r"][s].astype(np.int64) + 10 * k + w) * 10**7 + now + lag
    live = z["x"][s, np.searchsorted(z["off"], h), :, 5] > 0
    legal = live[:, K] & live[:, V]
    exact = (lag < 999) & ~a["tie"] & (k >= 0) & (k // 5 != w // 5) & np.isin(truth, keys)
    pair = np.where(exact, 5 * k + w % 5, 50)
    pair = np.where(legal[np.arange(len(s)), pair.clip(max=49)], pair, 50)
    trade = (path == 4) | (path == 6)
    slot = (b - w) % 5 - 1
    assert (slot[trade] >= 0).all() and (pair[trade] < 50).all()
    np.testing.assert_array_equal(R[pair[trade], slot[trade]], b[trade])
    assert live[trade, b[trade]].all()
    return dict(s=s, h=h, pair=pair, slot=np.where(trade, slot, 4), live=live, trade=trade)


def inputs(z, a):
    s, h, i, u = [a[k] for k in ("s", "h", "i", "u")]
    x = z["x"][s, np.searchsorted(z["off"], h)]
    rays = z["view"][s, np.searchsorted(z["hs"], h)]
    fog = z["veil"][s, np.searchsorted(z["hs"], h)]
    base = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    dist = np.linalg.norm(x[:, K, :3] - x[:, V, :3], axis=2)
    angle = degrees(x)
    aim = np.exp(-angle / 10) * rays * (x[:, :, 14, None] <= 0)

    def actor(v):
        return [
            v == i[:, None],
            v == u[:, None],
            x[:, v, 5] / 100,
            x[:, v, 6] / 100,
            x[:, v, 7] / 4500,
            x[:, v, 8].clip(0, 30) / 30,
            x[:, v, 14] > 0,
        ]

    def facing(p, q):
        ang = angle[:, p, q]
        return [rays[:, p, q], fog[:, p, q], np.exp(-ang / 30), aim[:, p, q], np.exp(-ang / 2) * rays[:, p, q]]

    core = [
        np.broadcast_to(h[:, None] / 32, dist.shape),
        np.broadcast_to(K < 5, dist.shape),
        np.exp(-dist / 500),
        np.exp(-dist / 1600),
        *actor(K),
        *actor(V),
        *facing(K, V),
        *facing(V, K),
    ]
    support = [
        aim.sum(1)[:, K],
        aim.sum(1)[:, V],
        aim.sum(2)[:, K],
        aim.sum(2)[:, V],
        rays.sum(2)[:, K],
        rays.sum(2)[:, V],
    ]
    move = []
    for dt in (-8, -16):
        old = z["x"][s, np.searchsorted(z["off"], h + dt)]
        seen = z["view"][s, np.searchsorted(z["hs"], h + dt)]
        ang = degrees(old)
        for p, q in ((K, V), (V, K)):
            move.extend(
                [
                    seen[:, p, q],
                    np.exp(-ang[:, p, q] / 10) * seen[:, p, q],
                    np.linalg.norm(x[:, p, :3] - old[:, p, :3], axis=2) / 64,
                    ((ang[:, p, q] - angle[:, p, q]) / 30).clip(-2, 2),
                ]
            )

    def cues(names):
        cols = []
        for name in names:
            for shift in (0, 8):
                cur = count(name, h[:, None] - 8 - shift, h[:, None] - shift, base)
                cols.extend([cur[:, K].clip(0, 3), cur[:, V].clip(0, 3)])
        return cols

    blocks = [
        np.stack(cols, 2).astype("f") for cols in (core, support, move, cues(("shot", "step")), cues(("give", "take")))
    ]

    def design(mode):
        modes = dict(basic=[1, 2, 3, 4], still=[2], mute=[3], solo=[1], damage=[4])
        return np.concatenate([cols * (j not in modes.get(mode, [])) for j, cols in enumerate(blocks)], axis=2)

    return x, design
