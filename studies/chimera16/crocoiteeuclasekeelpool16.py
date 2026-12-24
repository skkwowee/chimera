"""Train a shared T-side head on scheduled reads and observed deaths within the same folds."""

import numpy as np
from crocoiteeuclasecleatcount16 import relay
from crocoiteeuclasekeelclock16 import data, folds, impact, loom, margins, predict, read, rotate, store, total


def block(a, x, q):
    live = a["live"]
    hp = x[:, :, 0] / 100
    count = total(live)
    time = a["age"] / 2624
    kit = a["kit"]
    reach = live * np.exp(-a["path"][:, -1] / 900)
    m = margins(a)
    clock, cost = impact(m)
    base = np.c_[
        count,
        total(hp),
        time,
        time**2,
        time * (count[:, 0] - count[:, 1]),
        total(reach),
        reach.reshape(-1, 2, 5).max(2),
        kit.any(1),
        total(a["equipment"]),
        clock,
    ]
    yield "core", base
    legal = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    line = q["wall0"] & ~q["smoke0"] & legal
    for tag, order in [("aim", np.broadcast_to(np.arange(10), live.shape)), ("wrong", rotate(live))]:
        row = np.arange(len(live))[:, None]
        danger = np.exp(-q["angle0"][row, order] / 15) * (1 - q["flash0"][row, order, None] / 2).clip(0, 1) * line
        pressure = danger.max(1)
        net = (pressure * (2 - hp)).reshape(-1, 2, 5).max(2)
        attack = np.c_[net[:, 1] - net[:, 0], (cost * pressure).sum(1)]
        yield tag, np.c_[base, attack]


def balanced(mask, ids):
    return mask / np.bincount(ids)[ids]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    at = read("access", store)
    i = z["i"]
    y = b["win"][src]
    grid = dict(
        live=f["live"],
        age=n["age"],
        path=a["route"],
        equipment=a["gear"],
        kit=a["kit"],
        active=np.zeros_like(f["live"]),
        progress=np.zeros_like(f["live"], int),
    )
    g = dict(block(grid, n["x"][:, -1], read("ray", relay)))
    h = dict(block(at, z["x"][:, -1], z))
    out = {}
    for tag in g:
        x = np.vstack([g[tag], h[tag]])
        for k, tr, te in folds(b, src):
            train = balanced(tr, n["r"])
            kill = balanced(tr[:, i], at["r"])
            assert not (tr[te, np.arange(len(te))]).any()
            for wt in [0, 0.5, 1]:
                mask = np.c_[(1 - wt) * train, wt * kill]
                mask *= 500 / mask.sum(1, keepdims=True)
                for pen in [0.3, 3]:
                    prob = predict(x, np.r_[y, y[i]], mask, np.r_[te, te[i]], pen)
                    out[k + tag + str(int(10 * wt)) + "p" + str(int(10 * pen))] = prob
        print(tag)
    np.savez(store("pool"), **out)


if __name__ == "__main__":
    main()
