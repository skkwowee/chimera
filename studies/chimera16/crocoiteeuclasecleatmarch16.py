"""Trajectories of live retakers and holders relative to objective and each other."""

import numpy as np
from crocoiteeuclasecleatcount16 import data, store
from crocoiteeuclaselumenfield16 import rotate


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    live = f["live"]
    index = np.arange(len(r))
    first = np.unique(r, return_index=True, return_inverse=True)
    start = first[1][first[2]]
    assert (n["age"] == 32 + 64 * (index - start)).all()
    alt = rotate(live)
    path = a["route"][:, 1]
    pos = n["x"][:, -1, :, 2:5].astype(float)

    def friend(p):
        dist = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=-1)
        slot = np.arange(10)
        legal = live[:, None, :] & (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
        return (np.exp(-dist / 600) * legal).max(2)

    close = friend(pos)
    reach = live * np.exp(-path / 900)

    def best(q):
        return (q * live).reshape(len(r), 2, 5).max(2)

    def mean(q):
        return (q * live).reshape(len(r), 2, 5).sum(2) / count

    out = dict(context=np.c_[best(close), mean(close), best(close * reach), mean(close * reach)])
    for h in [1, 2, 4, 8]:
        old = np.maximum(index - h, start)
        elapsed = np.maximum(1, index - old)[:, None]
        assert (live <= f["live"][old]).all()
        dist = np.linalg.norm(pos - pos[old], axis=2)
        pace = (dist / (230 * elapsed)).clip(0, 1)
        approach = ((path[old] - path) / (230 * elapsed)).clip(-1, 1)
        change = close - friend(pos[old])
        out["pace" + str(h)] = np.c_[best(pace), mean(pace), mean(change), mean(abs(change))]
        for name, u in [("move", approach), ("swap", np.take_along_axis(approach, alt, axis=1)), ("speed", pace)]:
            front = u.clip(0)
            retreat = (-u).clip(0)
            out[name + str(h)] = np.c_[
                mean(u),
                best(front),
                best(retreat),
                best(front * reach),
                best(retreat * reach),
                best(front * close),
                mean(u * close),
                mean(u * reach),
                best(front * reach * a["kit"])[:, 1],
            ]
    np.savez(store("march"), **out)


if __name__ == "__main__":
    main()
