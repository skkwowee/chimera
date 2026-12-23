"""Measure fresh threats around both members of a still-live damage pair."""

import numpy as np
from crocoiteeuclasedriftslot16 import ledger, markers, rotate
from crocoiteeuclaseknellpulse16 import options, pulse
from crocoiteeuclaselumencap16 import data, drift, load, store


def live_slots(b, z, v):
    count = ledger(b, z)
    out = np.zeros((len(v["r"]), 10), bool)
    with np.load(drift("clock")) as f:
        c = dict(f)
    for t in np.unique(v["delay"]):
        i, j, _, _ = markers(b, z, c, t, count)
        alive = np.zeros_like(b["alive"], bool)
        alive[i, j] = True
        q = v["delay"] == t
        out[q] = alive[v["source"][q]]
    return out


def raw(bank, key, lag):
    f = {name: bank[key + str(lag) + "_" + name] for name in ("x", "age", "remain", "view", "veil", "shot")}
    x = f["x"].astype(float)
    xyz = x[:, :, :3].copy()
    xyz[:, :, 2] += 64 - 18 * x[:, :, 11]
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    return dict(**f, xyz=xyz, axis=axis)


def toward(f, target, perm=None):
    r = np.arange(len(target))
    xyz = f["xyz"]
    rel = xyz[r, target, None] - xyz
    dist = np.linalg.norm(rel, axis=2).clip(1)
    axis = f["axis"] if perm is None else f["axis"][r[:, None], perm]
    angle = np.arccos(((axis * rel).sum(2) / dist).clip(-1, 1))
    aim = np.exp(-angle * 7)
    clear = 1 - (f["remain"] / 2).clip(0, 1)
    seen = f["view"][r, :, target]
    ready = (f["x"][:, :, 8] > 0) & (f["x"][:, :, 9] == 0)
    return np.stack(
        [
            np.exp(-dist / 850),
            aim,
            aim * clear * seen,
            aim * seen,
            aim * f["veil"][r, :, target],
            aim * clear * seen * ready,
            seen,
            clear,
        ],
        2,
    ) * np.exp(-f["age"][:, None, None] / 96)


def fields(v, lm, s):
    g, h = v["g"], v["v"]
    r = np.arange(len(g))
    assert lm[r, h].all() and lm[r, g].all()
    perm = rotate(lm)

    def supporters(target):
        return lm & (np.arange(10) // 5 == target[:, None] // 5) & (np.arange(10) != target[:, None])

    def sides(f, wrong=False):
        def one(actor, target):
            a = toward(f, target, perm if wrong else None)
            return a[r, actor], (a * supporters(actor)[:, :, None]).max(1)

        victim, helped = one(h, g)
        shooter, cross = one(g, h)
        return np.stack([victim, helped, shooter, cross], 1)

    now = s[0]
    geo = sides(now)
    old = sides(s[16])
    wrong = sides(now, True)
    base = dict(options(v))["act"]
    age = now["age"]
    a = np.c_[base, age / 192, np.exp(-age / 16), age <= 8, age <= 32, age <= v["age"], now["shot"]]

    def cols(x, c):
        return x[:, :, c].reshape(len(r), -1)

    yield "age", a
    yield "range", np.c_[a, cols(geo, [0])]
    yield "axis", np.c_[a, cols(geo, [0, 1])]
    yield "clear", np.c_[a, cols(geo, [0, 1, 3])]
    yield "wrong", np.c_[a, cols(wrong, [0, 1, 2])]
    yield "lag", np.c_[a, cols(old, [0, 1, 2])]
    yield "duel", np.c_[a, cols(geo, [0]), cols(geo[:, [0, 2]], [1, 2])]
    aim = np.c_[a, cols(geo, [0, 1, 2])]
    yield "aim", aim
    yield "ready", np.c_[aim, cols(geo, [4, 5, 6])]
    yield "both", np.c_[aim, cols(old, [1, 2])]
    d = now["xyz"] - s[16]["xyz"]
    dist = np.linalg.norm(d, axis=2).clip(0, 150) / 100

    def motion(actor, target):
        rel = s[16]["xyz"][r, target] - s[16]["xyz"][r, actor]
        along = (rel * d[r, actor]).sum(1) / np.linalg.norm(rel, axis=1).clip(1) / 100
        return np.c_[dist[r, actor], along, (dist * supporters(actor)).max(1)]

    move = np.c_[motion(g, h), motion(h, g)]
    yield "move", np.c_[a, cols(geo, [0]), move]
    yield "full", np.c_[aim, move, cols(old, [1, 2])]
    yield "lean", np.c_[v["stock"], a[:, base.shape[1] :], cols(geo, [0, 1, 2]), pulse(v)[0]]


def main():
    b, d, v = data()
    _, z, _, _ = load()
    lm = live_slots(b, z, v)
    with np.load(store("snap")) as bank:
        s = {lag: raw(bank, "pair", lag) for lag in (0, 16)}
    print(lm.sum(), ((s[0]["x"][:, :, 5] <= 0) & lm).sum(), (s[0]["remain"] > 0).sum())
    np.savez(store("field"), **dict(fields(v, lm, s)))


if __name__ == "__main__":
    main()
