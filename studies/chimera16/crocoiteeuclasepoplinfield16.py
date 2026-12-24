"""As-of slot features and competing clocks for outgoing damage and conversions."""

import numpy as np
from crocoiteeuclasebatisteturn16 import death_time
from crocoiteeuclasechallisbase16 import store as challis
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclasepoplinray16 import heddle, read, rotate, store, weave
from crocoiteeuclasespoolfield16 import bearings, hits


def main():
    a = read("data", weave)
    g = read("grid", heddle)
    live = g["live"]
    h, j = np.where(live)
    i, u, v = a["i"], a["u"], a["v"]
    bank = np.full(live.shape, -1)
    bank[h, j] = np.arange(len(h))
    sender = bank[i, u]
    receiver = bank[i, v]

    def best(z, to=sender):
        m = np.zeros(len(h))
        np.maximum.at(m, to, z)
        return m

    def soon(z, to=sender):
        m = np.full(len(h), 9999)
        np.minimum.at(m, to, z)
        return m

    x = a["x"]
    p = x[:, -1]
    gap = p[i, v, 2:5] - p[i, u, 2:5]
    near = np.exp(-np.linalg.norm(gap, axis=1) / 650)
    speed = (p[h, j, 2:5] - x[h, -2, j, 2:5]) / 32
    toward = (unit(gap) * speed[sender]).sum(1)
    wall = a["wall0"][i, u, v]
    clear = wall & ~a["smoke0"][i, u, v]
    avail = (1 - a["flash0"][h, j] / 2).clip(0, 1)
    counts = live.reshape(-1, 2, 5).sum(2)
    out = dict(h=h, j=j, sender=sender, receiver=receiver, clear=clear, avail=avail, near=near)
    out["space"] = np.c_[
        j >= 5,
        counts[h, j // 5],
        counts[h, 1 - j // 5],
        g["age"][h] / 2624,
        p[h, j, 0] / 100,
        a["gear"][h, j],
        avail,
        np.exp(-g["path"][h, j] / 500),
        best(near),
        best(clear),
        best(clear, receiver),
    ]
    out["move"] = np.c_[np.linalg.norm(speed, axis=1), best(toward * near), best(-toward * near)]
    alt = rotate(live)
    target = bearings(p)[i, u, v]
    for tag, who, t in [("now", u, -1), ("old", u, 0), ("swap", alt[i, u], -1)]:
        angle = project(axis(x[:, t])[i, who], target)
        if tag == "now":
            np.testing.assert_allclose(angle, a["angle0"][i, u, v], atol=0.03)
        focus = np.exp(-angle / 15) * avail[sender]
        seen = focus * clear
        out[tag] = np.c_[
            best(focus), best(focus * near), best(seen), best(seen, receiver), best(focus * near, receiver)
        ]
        if tag == "now":
            out["focus"] = focus
            helper = np.bincount(receiver, seen)[receiver] - seen
            out["assist"] = np.c_[best(focus * helper), best(helper * near), best(seen * near)]
            for name, q in [("cue", v), ("fake", alt[i, v])]:
                fire, step = a["cues"][i, :, q].any(1).T
                out[name] = np.c_[best(focus * near * fire), best(focus * near * step), best(focus * step * ~clear)]
    before, dt = hits(a, i, u, v)
    out["past"] = np.c_[best(before), best(before, receiver)]
    out["sent"] = soon(dt)
    out["taken"] = soon(dt, receiver)
    out["death"] = death_time(a, h, j)
    side = np.full((len(live), 2), 9999)
    np.minimum.at(side, (h, j // 5), out["sent"])
    np.testing.assert_array_equal(side, read("exchange", challis)["delay"])
    first = side.min(1)
    win = (out["sent"] == first[h]) & (first[h] <= 128)
    sole = win & (np.bincount(h, win)[h] == 1)
    kill = read("label", challis)
    out["y"] = np.c_[sole & (first[h] <= 32), sole & (first[h] > 32), sole & (first[h] > 64), kill["victim"][h] == j]
    print("slots", len(j), out["y"][h < int(a["size"])].sum(0))
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
