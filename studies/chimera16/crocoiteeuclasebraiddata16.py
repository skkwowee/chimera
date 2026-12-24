"""Postplant risk of returning a kill under covering fire. All future events are labels only."""

import numpy as np
from crocoiteeuclasespooldata16 import OUT, read
from crocoiteeuclasespooldata16 import store as spool
from crocoiteeuclasespoolfield16 import axis, bearings, events, project, rotate


def store(k):
    return OUT / ("crocoiteeuclasebraid" + k + "-local.npz")


def deaths(o, i, j):
    rr, t, _, v, _, kind, _ = events()

    def key(r, j, t):
        return (r.astype(np.int64) * 10 + j) * 10**7 + t

    valid = (kind == 1) & (v >= 0) & (v < 10)
    bank = np.sort(key(rr, v, t)[valid])
    at = key(o["r"][i], j, o["tick"][i])
    return (np.r_[bank, 10**17][np.searchsorted(bank, at, "right")] - at).clip(max=9999)


def main():
    o = read("data", spool)
    f = read("field", spool)
    ray = read("ray", spool)
    i, j = f["i"], f["j"]
    u = o["u"][i]
    delay = o["reply"][i] - o["lag"][i]
    dt = deaths(o, i, j)
    lost = dt + o["lag"][i] <= 128
    reply = f["reply"]
    assert (dt[reply] >= delay[reply]).all()
    out = dict(lost=lost, safe=reply & ~lost, late=reply & (delay >= 32), delay=delay, dt=dt)
    alt = rotate(o["live"])[i, j]
    assert np.all((alt != j) == f["multiple"])
    clear = ray["wall"] & ~ray["smoke"]
    avail = (1 - ray["flash"] / 2).clip(0, 1)
    pos = bearings(o["x"][:, -1].astype(float))
    old = project(axis(o["x"][:, 2].astype(float))[:, :, None], pos)
    old[o["lag"] == 0] = ray["angle"][o["lag"] == 0]
    k = np.arange(10)[None]
    support = o["live"][i] & (k // 5 == u[:, None] // 5) & (k != u[:, None])
    for tag, who, angle in [("cover", j, ray["angle"]), ("wrong", alt, ray["angle"]), ("stale", j, old)]:
        open_ = clear[i[:, None], k, who[:, None]] & support
        focus = np.exp(-angle[i[:, None], k, who[:, None]] / 15) * avail[i] * support
        pressure = focus.max(1)
        out[tag] = np.c_[open_.sum(1), pressure, (focus * open_).max(1), pressure * f["nowaim"][:, 1]]
    own = f["nowerror"]
    rev = ray["angle"][i, u, j]
    out["shape"] = np.c_[
        np.exp(-own / 4), np.exp(-rev / 4), np.exp(-own / 45), np.exp(-rev / 45), f["risk"] * f["nowaim"][:, 1]
    ]
    for key, val in out.items():
        print(key, val.shape, val.mean(0))
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
