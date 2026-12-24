"""Score every survivor as the next casualty, including fights away from the original killer."""

import numpy as np
from crocoiteeuclasekeelclock16 import data, designs, folds, impact, loom, margins, predict, read, rotate, store


def options(a, z):
    live = a["live"]
    row, v = np.where(live)
    j = z["j"]
    h = z["h"]
    side = v // 5
    other = rotate(live)
    x = z["x"]
    pos = x[:, -1, :, 2:5]
    hp = x[:, -1, :, 0] / 100
    reach = np.exp(-a["path"][:, -1] / 900)
    sep = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3)
    legal = live[:, :, None] & live[:, None, :] & (np.arange(10)[None, :, None] // 5 != np.arange(10) // 5)
    near = legal * np.exp(-sep / 700)
    sp = np.linalg.norm(pos - x[:, 0, :, 2:5], axis=2) / 65
    link = j[row] == v
    opp = h[row] // 5 == side
    block, lost = impact(margins(a))

    def select(q):
        return q[row, v]

    count = live.reshape(-1, 2, 5).sum(2)
    base = np.c_[
        side,
        link,
        opp,
        count[row],
        select(hp),
        select(reach),
        select(sp),
        select(near.max(2)),
        select(near.sum(2)),
        block[row],
        select(lost),
    ]
    yield "base", base

    def signals(lag, alt):
        t = str(lag)
        angle = z["angle" + t]
        flash = z["flash" + t]
        if alt:
            ix = np.arange(len(j))[:, None]
            angle = angle[ix, other]
            flash = flash[ix, other]
        focus = np.exp(-angle / 15) * (1 - flash[:, :, None] / 2).clip(0, 1)
        line = legal & z["wall" + t] & ~z["smoke" + t]
        risk = line * focus
        support = risk.sum(1)[:, None, :] - risk
        return np.c_[
            select(line.any(1)),
            select(line.any(2)),
            select(risk.max(1)),
            select(risk.max(2)),
            select(risk.sum(1)),
            select((risk * support).max(2)),
            select((risk * near).max(1)),
            select((focus * near).max(1)),
            select(flash),
        ]

    view = signals(0, False)
    yield "view", np.c_[base, view]
    yield "wrong", np.c_[base, signals(0, True)]
    yield "lag", np.c_[base, signals(16, False)]
    for tag, w in [("cue", v), ("fake", other[row, v])]:
        c = z["cues"]
        yield tag, np.c_[base, view, c[row, :9, w].any(1), c[row, 9:, w].any(1)]


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    a = read("access", store)
    q = read("next", store)
    live = a["live"]
    row, v = np.where(live)
    first = q["delay"] <= 128
    target = (q["later"] == q["delay"][:, None]) & first[:, None] & live
    multiple = target.sum(1) > 1
    assert np.array_equal(target.any(1), first)
    i = z["i"]
    out = dict(row=row, v=v, target=target, multiple=multiple)
    for tag, x in options(a, z):
        mx = np.maximum.reduceat(x, np.r_[0, 1 + np.flatnonzero(np.diff(row))])
        pool = np.c_[dict(designs(a, z))["route"], mx[:, 13:]]
        for k, tr, te in folds(b, src):
            mask = tr[:, i]
            fold = te[i]
            key = k + tag
            out[key + "first"] = predict(pool, first, mask, fold, 65)
            out[key + "risk"] = predict(x, target[row, v], mask[:, row], fold[row], 65)
            out[key + "which"] = predict(x, target[row, v], (mask & first & ~multiple)[:, row], fold[row], 65)
            out[key + "dead"] = predict(x, ~q["alive"][row, v], mask[:, row], fold[row], 65)
        print(tag)
    np.savez(store("risk"), **out)


if __name__ == "__main__":
    main()
