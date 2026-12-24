"""Forecast who a potential shooter will kill. Compare source-specific cues against reassignment."""

import numpy as np
from crocoiteeuclasecalicofit16 import data, pop, race, read, store, weave
from crocoiteeuclaseheddlefield16 import axis, project
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasespoolfield16 import bearings


def inputs(a, f):
    i, u, v = a["i"], a["u"], a["v"]
    recv = f["receiver"]
    ids = np.full((len(a["r"]), 10, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    rev = ids[i, v, u]
    base = np.c_[f["space"][recv, 4:], f["move"][recv], f["near"]]
    yield "base", base
    focus = f["focus"]
    clear = f["clear"]
    state = np.c_[base, focus, clear, focus * clear, focus[rev], clear[rev]]
    yield "now", state
    rays = read("ray", pop)
    for name, line in [("motion", rays["drift"]), ("wrong", rays["wrong"]), ("lag", read("lag", pop)["lag"])]:
        path = np.c_[line[:, :2].mean(1), line[:, 2:].mean(1), line.mean(1) * focus]
        yield name, np.c_[state, path]
        if name == "motion":
            motion = np.c_[state, path]
    live = np.zeros((len(a["r"]), 10), bool)
    live[f["h"], f["j"]] = True
    alt = rotate(live)
    x = a["x"][:, 0]
    old = np.exp(-project(axis(x)[i, u], bearings(x)[i, u, v]) / 15)
    was = a["wall32"][i, u, v] & ~a["smoke32"][i, u, v]
    before = np.c_[motion, old, was, old * was, f["past"][recv]]
    yield "history", before
    for name, source in [("cue", v), ("swap", alt[i, v])]:
        fire, step = a["cues"][i, :16, source].any(1).T
        yield name, np.c_[before, fire, step, (focus - old) * fire, (focus - old) * step, step * ~was]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    h = f["sender"]
    order = np.argsort(h, kind="stable")
    reads = f["h"]
    eligible = (a["actor"][reads] == f["j"]) & a["yes"][reads]
    y = a["victim"][a["i"]] == a["v"]
    np.testing.assert_array_equal(np.bincount(h, y)[eligible], 1)
    out = {}
    for name, x in inputs(a, f):
        for k, q in race(b, a, x[order], h[order], reads, eligible, y[order], False):
            out[k + name] = q[np.argsort(order)]
        print(name, flush=True)
    np.savez(store("target"), **out)


if __name__ == "__main__":
    main()
