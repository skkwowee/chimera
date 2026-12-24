"""Conditional competition over all live unordered duels, sharing parameters across opening types."""

import numpy as np
from crocoiteeuclasetartanfit16 import data, fit, folds, pairs, pop, read, sat, store, weave


def designs(a, f, z, e, rev):
    i = a["i"][e]
    s = f["sender"]

    def both(x):
        return np.c_[np.maximum(x[e], x[rev]), np.minimum(x[e], x[rev])]

    aim = f["focus"]
    clear = f["clear"]
    sight = clear[e] | clear[rev]
    ray = read("ray", pop)
    lag = read("lag", pop)
    base = np.c_[
        f["space"][s[e], 1:4], f["near"][e], both(np.c_[aim, aim * clear, f["space"][s, 4:7], f["move"][s, 0]]), sight
    ]
    yield "current", base
    smoke = a["smoke0"][i, a["u"][e], a["v"][e]] | a["smoke0"][i, a["v"][e], a["u"][e]]
    for tag, line in [
        ("path", ray["drift"]),
        ("lag", lag["lag"]),
        ("wrong", ray["wrong"]),
        ("reverse", lag["reverse"]),
    ]:
        anyline = line[e] | line[rev]
        fraction = anyline.mean(1)
        path = np.c_[
            base, anyline[:, :2].mean(1), anyline[:, 2:].mean(1), fraction * f["near"][e], both(aim * line.mean(1))
        ]
        yield tag, path
        opening = ~sight & ~smoke & anyline.any(1)
        gate = np.c_[
            path,
            smoke,
            opening,
            sight * fraction,
            opening * fraction,
            opening * f["near"][e],
            opening * np.maximum(aim[e], aim[rev]),
        ]
        yield "gate" + tag, gate
        if tag == "path":
            history = np.c_[gate, both(np.c_[z["delta"], z["wall"][:, 1], f["past"][s, 0]])]
            yield "history", history
            yield "cover", np.c_[history, both(f["assist"][s, :2])]
            yield "cue", np.c_[history, both(z["full"].astype(float))]
            yield "fake", np.c_[history, both(z["full"][z["other"]].astype(float))]


def run(key, names):
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    e, rev, yes, _ = pairs(a)
    i = a["i"][e]
    order = np.argsort(i, kind="stable")
    late = yes & (a["dt"][i] > 32)
    early = a["yes"] & (a["dt"] <= 32)
    bank = {}
    for tag, x in designs(a, f, z, e, rev):
        if tag not in names:
            continue
        for k, tr, te in folds(b, a["src"]):
            bank[k + tag] = fit(x[order], late[order], i[order], a["r"], tr & ~early, te)[np.argsort(order)]
        print(tag, flush=True)
    np.savez(store(key), **bank)


if __name__ == "__main__":
    run("wide", ["current", "path", "gatepath", "history", "cover", "cue", "fake"])
