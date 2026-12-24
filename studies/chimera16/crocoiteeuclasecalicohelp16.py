"""Model the teammate response for every possible ordered duel, including no reply."""

import numpy as np
from crocoiteeuclasecalicofit16 import data, pop, race, read, store, weave


def grid(a, f):
    i, u, v = a["i"], a["u"], a["v"]
    ids = np.full((len(a["r"]), 10, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    potential = (v[:, None] // 5) * 5 + np.arange(5)
    other = ids[i[:, None], potential, u[:, None]]
    edge, m = np.where((other >= 0) & (potential != v[:, None]))
    idx = other[edge, m]
    e, h, count = np.unique(edge, return_inverse=True, return_counts=True)
    alt = np.arange(len(h)) + 1
    alt[count.cumsum() - 1] = count.cumsum() - count
    assert (h[alt] == h).all()
    assert (a["v"][idx] == u[edge]).all()
    return e, h, idx, alt, ids


def features(a, f, edge, idx, alt, ids):
    i, j, v = a["i"][idx], a["u"][idx], a["v"][idx]
    pos = a["x"][:, -1, :, 2:5]
    victim = a["v"][edge]
    sep = np.linalg.norm(pos[i, j] - pos[i, victim], axis=1)
    s, r = f["sender"][idx], f["receiver"][idx]
    base = np.c_[f["space"][s], f["move"][s], f["space"][r, 4:7], f["near"][idx], np.exp(-sep / 500)]
    yield "base", base
    rev = ids[i, v, j]
    focus = f["focus"][idx]
    clear = f["clear"][idx]
    state = np.c_[base, focus, clear, focus * clear, f["focus"][rev], f["clear"][rev]]
    yield "now", state
    lag = read("lag", pop)
    for name, line in [("motion", read("ray", pop)["drift"]), ("lag", lag["lag"]), ("back", lag["reverse"])]:
        q = line[idx]
        path = np.c_[q[:, :2].mean(1), q[:, 2:].mean(1), q.mean(1) * focus]
        yield name, np.c_[state, path]
        if name == "motion":
            yield "swap", np.c_[state, path[alt]]
            fire, step = a["cues"][i, :, v].any(1).T
            yield "cue", np.c_[state, path, fire, step, focus * fire, focus * step, f["past"][s]]


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, h, idx, alt, ids = grid(a, f)
    reads = a["i"][e]
    eligible = a["yes"][reads] & (a["victim"][reads] == a["v"][e]) & (a["actor"][reads] == a["u"][e])
    y = a["responder"][reads[h]] == a["u"][idx]
    np.testing.assert_array_equal(np.bincount(h, y)[eligible], a["reply"][reads[eligible]] <= 128)
    out = dict(edge=e[h], idx=idx)
    print(len(idx), len(e), eligible.sum(), flush=True)
    for name, x in features(a, f, e[h], idx, alt, ids):
        for k, q in race(b, a, x, h, reads, eligible, y, True):
            out[k + name] = q
        print(name, flush=True)
    np.savez(store("help"), **out)


if __name__ == "__main__":
    main()
