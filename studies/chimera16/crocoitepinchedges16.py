"""Directed candidate deaths and counterpressure at the current feed.
There are 50 possible attacker-victim edges before masking. The first
and second observed kills enter only the target dictionary."""

import numpy as np
from crocoitebearingnet16 import CACHE, degrees, events, rotate
from crocoiteforknet16 import labels
from crocoitepursebag16 import FILE as BAG


def edges():
    p = np.repeat(np.arange(10), 5)
    w = (1 - p // 5) * 5 + np.tile(np.arange(5), 10)
    return p, w


def targets(z):
    a = labels(z, 256)
    s = a["s"]
    key = z["r"].astype(np.int64) * 10**7 + z["t"]
    order = np.argsort(key)
    pos = np.searchsorted(key[order], key[s], "right")
    j = order[pos.clip(max=len(order) - 1)]
    edge = z["p"][j] * 5 + z["w"][j] % 5
    live = z["x"][s, 4, :, 5] > 0
    p, w = edges()
    valid = live[:, p] & live[:, w]
    has = (a["path"] > 0) & (a["path"] < 7)
    assert valid[np.arange(len(s)), edge][has].all()
    assert ((w[edge] == z["w"][j]) & (p[edge] == z["p"][j]))[has].all()
    # 0 no second, 1 fast exact return, 2 slower exact return,
    # 3 other answer, 4 repeat killer, 5 other loss on same side.
    second = np.select(
        [a["nxt"] == 999, a["exact"] & (a["nxt"] - a["lag"] <= 96), a["exact"], a["side"] != a["second"], a["repeat"]],
        [0, 1, 2, 3, 4],
        default=5,
    )
    first = np.where(has, edge, np.where(a["path"] == 7, 51, 50))
    a.update(firstedge=first, branch=second, valid=valid, feed=z["p"][s])
    return a


def build(z, a):
    s = a["s"]
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    i = np.arange(len(s))[:, None]
    p, w = edges()
    slot = np.arange(10)
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(s, f["s"])
        near = np.exp(-f["route"] / 850)
        line = np.exp(-f["direct"] / 850)
    with np.load(BAG) as f:
        np.testing.assert_array_equal(s, f["s"])
        held = f["held"][:, :, 0]
    view = z["view"][s, 3]
    fog = z["veil"][s, 3]

    def look(j):
        pose = x.copy()
        pose[:, :, 3:5] = z["x"][s, j, :, 3:5]
        return np.exp(-degrees(pose) / 12) * (x[:, :, 14, None] <= 0)

    current = look(4)
    old = look(1)
    opp = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    delta = x[:, :, :3] - z["x"][s, 1, :, :3]
    d = x[:, w, :3] - x[:, p, :3]
    unit = d / np.linalg.norm(d, axis=2, keepdims=True).clip(1.0)
    own = a["feed"][:, None] == slot
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    count = events(z)
    cue = np.stack([count(k, -16, 0, clock) for k in ("shot", "step", "give", "take")], 2).clip(0, 3)
    pose = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 4500,
            x[:, :, 8].clip(0, 30) / 30,
            x[:, :, 9],
            x[:, :, 10],
            x[:, :, 14] > 0,
            own,
            held,
            np.linalg.norm(delta, axis=2) / 60,
        ],
        2,
    )
    perm = rotate(live)

    def make(mode):
        aim = old if mode == "past" else current
        a1 = aim[:, p, w]
        a2 = aim[:, w, p]
        clear = view[:, p, w]
        alt = perm[:, w] if mode == "swap" else w
        facing = aim[i, p, alt]
        base = np.stack(
            [
                line[:, p, w],
                near[:, p, w],
                clear,
                fog[:, p, w],
                facing,
                a2,
                clear * facing,
                clear * a2,
                (delta[:, p] * unit).sum(2) / 60,
                -(delta[:, w] * unit).sum(2) / 60,
            ],
            2,
        )
        if mode == "static":
            base[:, :, 8:] = 0
        if mode == "unsigned":
            base[:, :, 4:8] = 0
        # For p killing w, coverage is another teammate of w aiming at p.
        weight = aim * (view + 0.3 * near) * opp
        victim = weight.sum(1)[:, w] - weight[:, p, w]
        answer = weight.sum(1)[:, p] - weight[:, w, p]
        shared = np.stack([victim, answer, victim * a1, answer * a1, weight.sum(2)[:, p], weight.sum(2)[:, w]], 2)
        if mode == "wrong":
            shared[:, :, 1] = weight.sum(1)[i, perm[:, p]] - weight[i, w, perm[:, p]]
            shared[:, :, 3] = shared[:, :, 1] * a1
        signal = cue[i, perm] if mode == "fake" else cue
        return np.concatenate(
            [
                pose[:, p],
                pose[:, w],
                base,
                shared * (mode not in ("pair", "unsigned")),
                signal[:, p] * (mode in ("full", "fake")),
                signal[:, w] * (mode in ("full", "fake")),
            ],
            2,
        ).astype("f")

    return make
