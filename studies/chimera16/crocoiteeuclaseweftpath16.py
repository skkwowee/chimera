"""Test recent damage, braking, incoming turns and actor-specific sound reports."""

import numpy as np
from crocoiteeuclasekeelclock16 import rotate
from crocoiteeuclasewarpcontact16 import labels
from crocoiteeuclasewarpsample16 import OUT, data, keel, loom, read, relay
from crocoiteeuclasewarpsample16 import store as warp


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def features(x, q, a, cues):
    from crocoiteeuclaserelaypair16 import axis, project

    live = a["live"]
    r, v = np.where(live)
    alt = rotate(live)
    x = x.astype(float)
    pos = x[:, -1, :, 2:5]
    gap = pos[:, None] - pos[:, :, None]
    dist = np.linalg.norm(gap, axis=3)
    legal = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    near = legal * np.exp(-dist / 850)
    gap[:, :, :, 2] += -19 - 14 * x[:, -1, None, :, 7] + 18 * x[:, -1, :, 7, None]
    direction = gap / np.linalg.norm(gap, axis=3, keepdims=True).clip(1)
    idx = np.arange(len(x))[:, None]
    prior = project(axis(x[:, 0])[:, :, None], direction)
    recent = project(axis(x[:, 1])[:, :, None], direction)
    angle = q["angle0"]
    visible = q["wall0"] & ~q["smoke0"] & legal
    focus = np.exp(-angle / 15)
    turn = ((prior - angle) / 30).clip(0, 1)
    latest = ((recent - angle) / 15).clip(0, 1)
    speed = np.linalg.norm(pos - x[:, 1, :, 2:5], axis=-1)
    prev = np.linalg.norm(x[:, 1, :, 2:5] - x[:, 0, :, 2:5], axis=-1)
    damage = (x[:, 0, :, 0] - x[:, -1, :, 0]).clip(0, 100) / 100

    def movement(w):
        return np.c_[
            speed[r, w] / 32,
            prev[r, w] / 32,
            damage[r, w],
            (prev[r, w] > 12) & (speed[r, w] < 6),
            (turn * near)[r, w].max(1),
            (latest * near)[r, w].max(1),
            (turn * focus * visible)[r, w].max(1),
        ]

    def response(order):
        events = cues.transpose(0, 2, 1, 3)[idx, order]
        fire, steps = events[:, :, :23].any(2).transpose(2, 0, 1)

        def block(report):
            cue = report[:, None] * near
            return np.c_[
                cue.max(2)[r, v],
                (cue * turn).max(2)[r, v],
                (cue * focus).max(2)[r, v],
                (cue * turn * visible).max(1)[r, v],
            ]

        return np.c_[block(fire), block(steps)]

    def pressure(w):
        ix = (r, w)
        danger = focus * visible
        return np.c_[
            (danger * (1 - focus.transpose(0, 2, 1))).max(1)[ix],
            (danger * turn).max(1)[ix],
            (danger * latest).max(1)[ix],
            (danger * near).max(1)[ix],
            (danger * damage[:, None]).max(1)[ix],
        ]

    return dict(
        motion=movement(v),
        rotated=movement(alt[r, v]),
        response=response(np.broadcast_to(np.arange(10), live.shape)),
        fakecue=response(alt),
        recent=pressure(v),
        swapped=pressure(alt[r, v]),
    )


def main():
    b, d, src, n, f, a, count, route = data()
    at = read("access", keel)
    z = read("anchor", loom)
    ex = read("expand", warp)
    ray = read("ray", warp)
    orig = read("ray", relay)
    take = (np.r_[n["age"], ex["age"]] - 32) % 256 == 0

    def flat(x, y):
        return np.concatenate([x, y])[take]

    live = flat(f["live"], ex["live"])
    q = {k: flat(orig[k], ray[k]) for k in ["angle0", "wall0", "smoke0", "flash0"]}
    x = flat(n["x"][:, [1, 2, 3]], ex["x"][:, [1, 2, 3]])
    grid = dict(
        live=live,
        kit=flat(a["kit"], ex["kit"]),
        path=flat(a["route"], ex["path"]),
        age=flat(n["age"], ex["age"]),
        active=np.zeros_like(live),
        progress=np.zeros_like(live, int),
    )
    cues = flat(n["cue"], ex["cue"])
    delay = flat(f["delay"], labels(ex))
    row, v = np.where(live)
    target = (delay[row, v] <= 128) & (delay[row, v] == delay.min(1)[row])
    train = features(x, q, grid, cues)
    test = features(z["x"][:, [0, 1, 4]], z, at, z["cues"][:, ::-1, :, :2])
    kr, kv = np.where(at["live"])
    resp = kv // 5 == z["h"][kr] // 5
    killer = kv == z["j"][kr]
    other = rotate(at["live"])[kr, kv]
    role = np.c_[np.ones(len(kr)), resp, killer]
    fake = np.c_[np.ones(len(kr)), resp, other == z["j"][kr]]
    out = {key: np.vstack([train[key], test[key]]) for key in train}

    def pad(value):
        return np.vstack([np.zeros((len(row), value.shape[1])), value])

    y = read("risk", keel)["target"][kr, kv]
    out.update(
        role=pad(role),
        swap=pad(fake),
        src=np.r_[np.r_[src, ray["ref"]][take][row], src[at["i"]][kr]],
        y=np.r_[target, y],
        r=np.r_[flat(n["r"], ex["r"])[row], at["r"][kr]],
        kr=kr,
        kv=kv,
    )
    print(len(row), len(kr), target.sum(), y.sum())
    np.savez(store("path"), **out)


if __name__ == "__main__":
    main()
