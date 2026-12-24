"""Unify ordinary and kill-time features, including clock, movement and recent cue timing."""

import numpy as np
from crocoiteeuclasekeelclock16 import impact, margins, rotate
from crocoiteeuclasewarpcontact16 import labels, options
from crocoiteeuclasewarpsample16 import OUT, data, keel, loom, read, relay
from crocoiteeuclasewarpsample16 import store as warp


def store(k):
    return OUT / ("crocoiteeuclaseweft" + k + "-local.npz")


def features(x, q, a, cues):
    live = a["live"]
    row, v = np.where(live)
    base = dict(options(x, q, live, cues, a["path"]))
    block, cost = impact(margins(a))
    other = rotate(live)
    out = {key: np.c_[base[key], block[row], cost[row, v]] for key in ["base", "view", "wrong", "stale"]}
    for key, w in [("sound", v), ("fake", other[row, v])]:
        recent = cues[row, -9:, w].any(1)
        old = cues[row, :-9, w].any(1)
        out[key] = np.c_[recent, old]
    return out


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
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
