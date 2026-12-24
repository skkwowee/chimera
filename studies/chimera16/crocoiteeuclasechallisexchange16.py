"""Aggregate pressure as a contest per target, with live-pair distance and cue controls."""

import numpy as np
from crocoiteeuclasechallisbase16 import read, store, weave
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasesergegrid16 import heddle
from crocoiteeuclasespoolfield16 import bearings, hits


def main():
    a = read("data", weave)
    g = read("grid", heddle)
    live = g["live"]
    i, j, u = a["i"], a["u"], a["v"]
    bank = np.full((len(live), 10, 10), -1)
    bank[i, j, u] = np.arange(len(i))
    rev = bank[i, u, j]
    assert (rev >= 0).all()
    p = a["x"][:, -1]
    gap = p[i, u, 2:5] - p[i, j, 2:5]
    dist = np.linalg.norm(gap, axis=1)
    near = np.exp(-dist / 700)
    hp = p[i, u, 0] / 100
    route = np.exp(-g["path"][i, u] / 500)
    closing = (unit(gap) * (p[i, j, 2:5] - a["x"][i, -2, j, 2:5])).sum(1) / 32
    visible = a["wall0"][i, j, u] & ~a["smoke0"][i, j, u]
    avail = (1 - a["flash0"][i, j] / 2).clip(0, 1)
    alt = rotate(live)
    recent, delay = hits(a, i, j, u)
    target = bearings(p)[i, j, u]

    def net(v):
        z = np.zeros((len(live), 2))
        np.maximum.at(z, (i, j // 5), v)
        return z[:, 0] - z[:, 1]

    def aggregate(v):
        z = np.zeros((len(live), 10))
        np.add.at(z, (i, u), v)
        return z

    def side(v):
        return v[:, 5:].sum(1) - v[:, :5].sum(1)

    out = {}
    for tag, who, end in [("now", j, -1), ("old", j, 0), ("swap", alt[i, j], -1)]:
        angle = project(axis(a["x"][:, end])[i, who], target)
        sight = avail * np.exp(-angle / 15) * visible
        danger = avail * np.exp(-angle / 15) * near
        threat = aggregate(sight)
        total = 1 - np.exp(-threat)
        own = sight[rev]
        focus = sight * (1 - own)
        support = (threat[i, u] - sight).clip(0, 1)
        out[tag] = np.c_[
            side(total),
            net(focus * hp),
            net(focus * route),
            net(focus * near),
            net(danger * closing.clip(0, 1)),
            net(sight * support),
            net(danger * support),
        ]
        if tag == "now":
            out["hurt"] = np.c_[net(recent * danger), net(recent[rev] * danger)]
            for name, src in [("actual", u), ("other", alt[i, u])]:
                fire, step = a["cues"][i, :, src].any(1).T
                out[name] = np.c_[
                    net(danger * step), net(danger * fire), net(danger * step * ~visible), net(danger * fire * ~visible)
                ]
    dt = np.full((len(live), 2), 9999)
    np.minimum.at(dt, (i, j // 5), delay)
    out["delay"] = dt
    np.savez(store("exchange"), **out)


if __name__ == "__main__":
    main()
