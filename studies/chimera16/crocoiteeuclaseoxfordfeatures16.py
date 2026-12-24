"""Player-centric inputs at the read and future training marks kept separate."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project
from crocoiteeuclaseoxfordpool16 import data, pairs, pop, read, sat, store, tar, weave
from crocoiteeuclasespoolfield16 import bearings


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    hit = read("hit", tar)
    ray = read("ray", pop)
    lag = read("lag", pop)
    e, rev, yes, y = pairs(a)
    i, u, v = a["i"], a["u"], a["v"]
    s = f["sender"]
    j = i[e]
    speed = z["speed"]
    focus = f["focus"]
    facing = []
    for t in range(4):
        x = a["x"][:, t]
        angle = project(axis(x)[i, u], bearings(x)[i, u, v])
        facing.append(np.exp(-angle / 15))
    facing = np.array(facing).T
    actor = np.c_[
        u < 5,
        f["space"][s, 1:8],
        f["near"],
        focus,
        f["clear"],
        f["clear"] * focus,
        speed[:, -1],
        z["align"][:, -1],
        a["x"][i, -1, u, 7],
    ]
    out = dict(read=j)

    def pack(x):
        return np.stack([x[e], x[rev]], axis=1).astype("f")

    out["state"] = pack(actor)
    for tag, q in [("path", ray["drift"]), ("lag", lag["lag"]), ("wrong", ray["wrong"])]:
        out[tag] = pack(np.c_[q[:, :2].mean(1), q[:, 2:].mean(1), q.mean(1) * focus])
    out["trajectory"] = pack(
        np.c_[facing[:, :3], z["wall"][:, :3], speed[:, :2], z["delta"], speed[:, 1] - speed[:, 2]]
    )
    out["support"] = pack(f["assist"][s, :2])
    out["injury"] = pack(np.c_[f["past"][s], hit["gunpast"]])
    for name, idx in [("sound", np.arange(len(i))), ("swap", z["other"])]:
        fire = a["cues"][i, :, v[idx], 0]
        step = a["cues"][i, :, v[idx], 1]
        bins = np.c_[fire.reshape(-1, 4, 8).any(2), step.reshape(-1, 4, 8).any(2)]
        out[name] = pack(np.c_[bins, z["burst"][idx] * z["delta"][:, None], z["full"][idx] * focus[:, None]])
    left, right = hit["gun"][e], hit["gun"][rev]
    exchange = (left != right) & (np.minimum(left, right) <= 128)
    prior = exchange & (np.minimum(left, right) + 8 <= a["dt"][j]) & yes
    out["target"] = np.c_[y, left < right, left < right, prior]
    out["mask"] = np.c_[yes, exchange, prior, yes]
    print(yes.sum(), exchange.sum(), prior.sum(), flush=True)
    np.savez(store("features"), **out)


if __name__ == "__main__":
    main()
