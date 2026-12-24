"""Can a teammate swing for a return? Compare angle at the killer with spacing at the victim."""

import numpy as np
from crocoiteeuclasecalicofit16 import data, pop, race, read, weave
from crocoiteeuclasecalicohelp16 import grid
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclaseoxfordpool16 import sat


def designs(a, f, edge, idx, alt, ids):
    i, u, v = a["i"][idx], a["u"][idx], a["v"][idx]
    t = a["v"][edge]
    s, r = f["sender"][idx], f["receiver"][idx]
    back = ids[i, v, u]

    def geometry(q):
        p = a["x"][:, q, :, 2:5]

        def vec(j, k):
            return p[i, j] - p[i, k]

        def length(x):
            return np.linalg.norm(x, axis=1)

        def spread(x, y):
            return (1 - (x * y).sum(1) / np.maximum(length(x) * length(y), 1)).clip(0, 2)

        return np.c_[
            length(vec(u, t)),
            length(vec(u, v)),
            length(vec(t, v)),
            spread(vec(u, v), vec(t, v)),
            spread(vec(v, u), vec(t, u)),
            abs(vec(u, t)[:, 2]),
        ]

    g = geometry(-1)
    gap, dist, duel, angle, turn, height = g.T
    near = np.exp(-gap / 500)
    clear = f["clear"][idx]
    focus = f["focus"][idx]
    base = np.c_[f["space"][s, :7], f["space"][r, 4:7]]
    yield "base", base
    yield "gap", np.c_[base, near]
    yield "angle", np.c_[base, angle]
    shape = np.c_[near, angle, np.exp(-dist / 650), np.exp(-duel / 650)]
    yield "shape", np.c_[base, shape]
    yield "rotate", np.c_[base, shape[alt]]
    yield "arc", np.c_[base, shape, turn, np.exp(-height / 80), near * angle, np.exp(-angle * 10), np.exp(-gap / 150)]
    yield "distance", np.c_[base, shape[:, [0, 2, 3]]]
    motion = geometry(-2) - g
    motion[:, :3] /= 100
    motion[:, 5] /= 100
    yield "swing", np.c_[base, shape, motion]
    yield "older", np.c_[base, shape, (geometry(-3) - geometry(-2)) / np.array([100, 100, 100, 1, 1, 100])]
    yield "swap", np.c_[base, shape, motion[alt]]
    view = np.c_[clear, focus, f["focus"][back], focus * clear]
    yield "view", np.c_[base, shape, view]
    drift = read("ray", pop)["drift"][idx]
    line = np.c_[drift[:, :2].mean(1), drift[:, 2:].mean(1), drift.mean(1) * focus]
    yield "ray", np.c_[base, shape, view, line]
    yield "linewrong", np.c_[base, shape, view, line[alt]]
    z = read("field", sat)
    for tag, who in [("cue", idx), ("wrong", z["other"][idx])]:
        fire, step = a["cues"][i, :, a["v"][who]].any(1).T
        yield tag, np.c_[base, shape, view, line, fire, step, fire * z["delta"][idx], step * z["delta"][idx]]
    yield "close", np.c_[base, near, clear, focus]
    yield "small", np.c_[f["space"][s, 1:3], near, angle, clear, focus]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, h, idx, alt, ids = grid(a, f)
    reads = a["i"][e]
    eligible = a["yes"][reads] & (a["victim"][reads] == a["v"][e]) & (a["actor"][reads] == a["u"][e])
    y = a["responder"][reads[h]] == a["u"][idx]
    out = dict(edge=e[h], idx=idx)
    for tag, x in designs(a, f, e[h], idx, alt, ids):
        for k, q in race(b, a, x, h, reads, eligible, y, True):
            out[k + tag] = q.astype("f")
        print(tag, flush=True)
    np.savez(path("race"), **out)


if __name__ == "__main__":
    main()
