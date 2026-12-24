"""Enumerate legal casualty sets, preserving slot identities and all teammate fallbacks."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasewanelaw16 import data, store


def alternatives(live):
    bit = 1 << np.arange(10)
    code = live @ bit
    rows = (code[:, None] & np.arange(1024)) == np.arange(1024)
    i, j = np.where(rows)
    assert len(i) == (2 ** live.sum(1)).sum()
    return i.astype(np.int32), j.astype(np.int16), (j[:, None] & bit) > 0


def closure(a, f, tag):
    speed = (2 * (a["route"][:, 0] - a["route"][:, 1])).clip(0, 230)
    if tag == "still":
        speed *= 0
    if tag == "wrong":
        speed = np.take_along_axis(speed, rotate(f["live"]), axis=1)
    return (a["route"][:, 1] - speed * 2).clip(0)


def roles(i, dead, a, n, f, tag):
    path = closure(a, f, tag)
    ready = 39 - n["age"][:, None] / 64 - (path - 60).clip(0) / 230 - np.where(a["kit"], 5, 10)
    live = f["live"]
    reach = np.exp(-path / 900) * live
    slack = live * ((ready + 8) / 18).clip(0, 1)
    hp = n["x"][:, -1, :, 0] / 100

    def fall(value):
        old = value.reshape(-1, 2, 5).max(2)
        return old[i] - (value[i] * ~dead).reshape(-1, 2, 5).max(2)

    def net(value):
        lost = (value[i] * dead).reshape(-1, 2, 5).sum(2)
        return lost[:, 1] - lost[:, 0]

    old = slack[:, 5:].max(1)
    q = fall(slack)[:, 1]
    drop = fall(reach)
    t = dead[:, :5].sum(1)
    return np.c_[q, drop, net(reach), net(hp), net(a["gear"]), net(a["kit"]), q * t, old[i] * t].astype("f")


def main():
    b, d, src, n, f, a, count, route = data()
    live = f["live"]
    i, j, dead = alternatives(live)
    lost = dead.reshape(-1, 2, 5).sum(2)
    actual = (f["delay"] <= 128) & live
    take = np.flatnonzero(j == (actual @ (1 << np.arange(10)))[i])
    np.testing.assert_array_equal(i[take], np.arange(len(live)))
    out = dict(i=i, j=j, take=take, core=np.c_[lost, lost == count[i]].astype("f"))
    for tag in ["toward", "still", "wrong"]:
        out[tag] = roles(i, dead, a, n, f, tag)
        assert not out[tag][j == 0].any()
    np.savez(store("sets"), **out)


if __name__ == "__main__":
    main()
