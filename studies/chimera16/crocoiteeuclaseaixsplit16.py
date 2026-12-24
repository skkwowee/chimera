"""Separate direction of travel, gaze history and angular momentum on the same candidate sets."""

import numpy as np
from crocoiteeuclaseaixrace16 import build, data, race, read, store, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("field", store)
    ext = read("axis", store)
    order, reads, h, count, alt = build(a, l)
    base = np.c_[z["base"][order], z["vision"][order], z["context"][order]]
    move = z["move"][order]
    turn = ext["move"][order]
    gaze = np.c_[move[:, :7], turn[:, :3], turn[:, 9:14]]
    walk = np.c_[move[:, 7:], turn[:, 3:9], turn[:, 14:]]
    old = np.c_[turn[:, :2], turn[:, 3:5], turn[:, 6:8], turn[:, 9:12]]
    out = {}
    inputs = dict(
        still=base,
        gaze=np.c_[base, gaze],
        walk=np.c_[base, walk],
        old=np.c_[base, old],
        both=np.c_[base, gaze, walk],
        fakewalk=np.c_[base, gaze, walk[alt]],
        fakegaze=np.c_[base, gaze[alt], walk],
        speed=np.c_[base, gaze, move[:, 7:]],
    )
    for tag, x in inputs.items():
        for mode, limit in [("fast", 28), ("late", 60)]:
            y = l["delay"][order] <= limit
            eligible = (np.bincount(h, y) == 1) & (count > 1)
            for k, p in race(b, a, x, h, reads, eligible, y, False):
                out[k + mode + tag] = p.astype("f")
        print(tag, flush=True)
    np.savez(store("split"), **out)


if __name__ == "__main__":
    main()
