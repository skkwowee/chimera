"""Separate helper access, killer escape and alignment with the available side."""

import numpy as np
from crocoiteeuclaselyonrace16 import data, grid, path, pop, race, read, weave
from crocoiteeuclaselyonrace16 import designs as base
from crocoiteeuclaseoxfordpool16 import sat


def designs(a, f, edge, idx, alt, ids):
    x = next(q for name, q in base(a, f, edge, idx, alt, ids) if name == "view")
    p = read("peek", path)
    line = p["line"]
    free = p["free"]
    i, u, v = a["i"][idx], a["u"][idx], a["v"][idx]
    rev = ids[i, v, u]
    z = read("field", sat)

    def probes(arr):
        return np.c_[arr.any(2), arr.all(2)]

    access = probes(line)
    escape = probes(free & ~line)
    yield "space", np.c_[x, probes(free)[idx]]
    yield "wide", np.c_[x, access[idx]]
    yield "other", np.c_[x, access[z["other"][idx]]]
    yield "swap", np.c_[x, access[idx[alt]]]
    yield "exit", np.c_[x, escape[rev]]
    yield "cross", np.c_[x, access[idx], escape[rev]]
    yield "short", np.c_[x, line[idx, 0].any(1)]
    yield "long", np.c_[x, line[idx, 2].any(1)]
    yield "average", np.c_[x, line[idx].mean((1, 2)), (free[rev] & ~line[rev]).mean((1, 2))]
    pos = a["x"][:, -1, :, 2:4]
    delta = pos[i, v] - pos[i, u]
    side = np.c_[-delta[:, 1], delta[:, 0]]
    side /= np.maximum(1, np.linalg.norm(side, axis=1, keepdims=True))
    for tag, j in [("velocity", -2), ("old", -3)]:
        move = a["x"][i, j + 1, u, 2:4] - a["x"][i, j, u, 2:4]
        drift = (side * move).sum(1).clip(-32, 32) / 32
        bias = line[idx, :, 1].mean(1) - line[idx, :, 0].mean(1)
        yield tag, np.c_[x, access[idx], abs(drift), drift * bias]
        if tag == "velocity":
            yield "rotated", np.c_[x, access[idx], abs(drift), drift * bias[alt]]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, h, idx, alt, ids = grid(a, f)
    reads = a["i"][e]
    eligible = a["yes"][reads] & (a["victim"][reads] == a["v"][e]) & (a["actor"][reads] == a["u"][e])
    y = a["responder"][reads[h]] == a["u"][idx]
    out = {}
    for tag, x in designs(a, f, e[h], idx, alt, ids):
        for k, q in race(b, a, x, h, reads, eligible, y, True):
            out[k + tag] = q.astype("f")
        print(tag, flush=True)
    np.savez(path("corner"), **out)


if __name__ == "__main__":
    main()
