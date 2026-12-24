"""Which teammate gets the kill, given the victim? Also reverse the question."""

import numpy as np
from crocoiteeuclasecalicofit16 import data, inputs, pop, race, read, weave
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclaseoxfordpool16 import sat


def store(k):
    return path(k).with_name("crocoiteeuclasenimes" + k + "-local.npz")


def variants(a, f):
    z = read("field", sat)
    p = read("peek", path)
    line = p["line"]
    free = p["free"]
    op = line.mean((1, 2))
    shut = (free & ~line).mean((1, 2))
    i, u, v = a["i"], a["u"], a["v"]
    ids = np.full((len(a["r"]), 10, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    rev = ids[i, v, u]

    def rotate(group):
        order = np.argsort(group, kind="stable")
        j = np.arange(len(i)) + 1
        n = np.bincount(group)
        j[n.cumsum() - 1] = n.cumsum() - n
        out = order[j[np.argsort(order)]]
        assert (group[out] == group).all()
        return out

    alt = rotate(f["receiver"])
    both = rotate(f["sender"])
    base = dict(inputs(a, f))
    x = base["motion"]
    yield "now", base["now"]
    yield "motion", x

    def sides(q):
        return np.c_[op[q], shut[rev[q]]]

    yield "view", np.c_[x, sides(np.arange(len(i)))]
    yield "flipped", np.c_[x, sides(rev)]
    yield "actor", np.c_[x, sides(alt)]
    yield "target", np.c_[x, sides(both)]
    yield "free", np.c_[x, free.mean((1, 2)), free[rev].mean((1, 2))]
    corners = np.c_[op, shut, op[rev], shut[rev]]
    yield "all", np.c_[x, corners]
    yield "swapactor", np.c_[x, corners[alt]]
    yield "swaptarget", np.c_[x, corners[both]]
    yield "noaim", np.c_[base["base"], corners]
    yield "noray", np.c_[base["now"], corners]
    pos = a["x"][:, -1, :, 2:4]
    delta = pos[i, v] - pos[i, u]
    side = np.c_[-delta[:, 1], delta[:, 0]]
    side /= np.maximum(1, np.linalg.norm(side, axis=1, keepdims=True))
    bias = line[:, :, 1].mean(1) - line[:, :, 0].mean(1)
    for tag, j in [("swing", -2), ("lag", -3)]:
        move = a["x"][i, j + 1, u, 2:4] - a["x"][i, j, u, 2:4]
        drift = (side * move).sum(1).clip(-32, 32) / 32
        yield tag, np.c_[x, corners, abs(drift), drift * bias]
        if tag == "swing":
            yield "wrong", np.c_[x, corners, abs(drift), drift * bias[alt]]
    for tag, idx in [("cue", np.arange(len(i))), ("fake", z["other"])]:
        gun, step = a["cues"][i, :, v[idx]].any(1).T
        yield tag, np.c_[x, corners, gun, step, gun * z["delta"], step * z["delta"], gun * op, step * op]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    reads = f["h"]
    out = {}
    for name, x in variants(a, f):
        for role, group, known, answer, slot in [
            ("killer", "receiver", "victim", "actor", "u"),
            ("victim", "sender", "actor", "victim", "v"),
        ]:
            h = f[group]
            order = np.argsort(h, kind="stable")
            eligible = (a[known][reads] == f["j"]) & a["yes"][reads]
            y = a[answer][a["i"]] == a[slot]
            np.testing.assert_array_equal(np.bincount(h, y)[eligible], 1)
            for k, q in race(b, a, x[order], h[order], reads, eligible, y[order], False):
                out[k + role + name] = q[np.argsort(order)].astype("f")
        print(name, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
