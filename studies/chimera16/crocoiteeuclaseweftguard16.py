"""Disentangle teammate access, actual aim, defuser aim and aim timing at the first touch."""

import numpy as np
from crocoiteeuclaseweftprobe16 import data, folds, inputs, predict, read, rotate, store


def designs(o, q, s):
    ix = np.where(o["actual"])[0]
    x = o["x"][ix, 32]
    live = x[:, :, 0] > 0
    who = o["j"][ix]
    m = np.arange(len(ix))
    t = live[:, :5]
    ct = live[:, 5:]
    off = ct & (np.arange(5, 10) != who[:, None])
    pos = x[:, :, 2:5]
    gap = np.linalg.norm(pos[:, 5:, None] - pos[:, None, :5], axis=-1)
    legal = off[:, :, None] & t[:, None, :]
    line = q["wall0"][ix, 5:, :5] & ~q["smoke0"][ix, 5:, :5] & legal
    near = np.exp(-gap / 700)

    def peak(x):
        return x.max((1, 2))

    ids = s["i"]
    start = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    init = dict(inputs(o, q, s))["aim"]
    base = np.c_[np.maximum.reduceat(init, start), np.minimum.reduceat(init, start)[:, 7:]][ix]
    yield "base", base
    clock = 41 - o["age"][ix] / 64
    margin = clock - np.where(o["kit"][ix, who], 5.0, 10.0)
    slack = np.c_[base, margin < 0, margin.clip(-3, 5) / 5, (off * o["kit"][ix, 5:]).any(1), x[m, who, 0] / 100]
    yield "slack", slack
    cover = np.c_[slack, line.any((1, 2)), peak(line * near), peak(legal * near)]
    yield "line", cover
    alt = rotate(live)[:, 5:]
    team = live.copy()
    team[m, who] = False
    peer = rotate(team)[:, 5:]
    for tag, idx, lag in [
        ("aim", np.broadcast_to(np.arange(5, 10), off.shape), 0),
        ("rotate", alt, 0),
        ("other", peer, 0),
        ("defuser", np.broadcast_to(who[:, None], off.shape), 0),
        ("lag", np.broadcast_to(np.arange(5, 10), off.shape), -16),
    ]:
        angle = q["angle" + str(lag)][ix[:, None], idx, :5]
        ability = (1 - q["flash0"][ix[:, None], idx] / 2).clip(0, 1)
        focus = np.exp(-angle / 15) * ability[:, :, None]
        yield tag, np.c_[cover, peak(line * focus), peak(legal * focus)]


def main():
    b, d, src, n, f, a, count, route = data()
    o = read("tap", store)
    q = read("ray", store)
    s = read("answer", store)
    z = read("probe", store)
    ix = z["actual"]
    out = {}
    for tag, x in designs(o, q, s):
        for k, tr, te in folds(b, o["src"][ix]):
            for task in ["hold", "win"]:
                for penalty in [5, 20, 60]:
                    out[k + tag + task + str(penalty)] = predict(x, z[task], tr, te, penalty)
        print(tag)
    np.savez(store("guard"), **out)


if __name__ == "__main__":
    main()
