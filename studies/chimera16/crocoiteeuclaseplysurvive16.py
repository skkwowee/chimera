"""Given a prospective ordered pair, forecast survival and a firearm return after the kill."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, expit, fit, folds, labels, read, weave
from crocoiteeuclaseplywall16 import store
from crocoiteeuclaseweavedata16 import events


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    yes, _, a, j = labels(h)
    r = h["r"]
    n = int(h["size"])
    rr, t, actor, victim, gun, kind, _ = events()

    def key(r, v, t):
        return (r.astype(np.int64) * 10 + v) * 10**7 + t

    ids = np.flatnonzero((kind == 1) & (victim >= 0) & (victim < 10))
    bank = key(rr, victim, t)
    ids = ids[np.argsort(bank[ids])]
    bank = bank[ids]
    start = key(r, a, h["tick"] + h["dt"])
    loc = np.searchsorted(bank, start, "right")
    at = ids[loc.clip(max=len(ids) - 1)]
    dead = (np.r_[bank, 10**17][loc] - start <= 128) & yes
    reply = dead & (gun[at] == 1) & (actor[at] >= 0) & (actor[at] < 10) & (actor[at] // 5 == j // 5) & (actor[at] != j)
    assert (reply[yes & (h["dt"] <= 128)] == (h["reply"][yes & (h["dt"] <= 128)] <= 128)).all()
    i, u, v = h["i"], h["u"], h["v"]
    win = yes[i] & (u == a[i]) & (v == j[i])
    np.testing.assert_array_equal(i[win], np.flatnonzero(yes))
    q = read("nav", store)
    bend = read("aim", store)
    proximity = np.exp(-q["route"][:, -1] / 1000)
    mat = np.zeros((len(r), 10, 10))
    mat[i, u, v] = proximity
    support = mat[i, :, u].copy()
    support[np.arange(len(i)), v] = 0
    root = np.c_[z["state"], z["now"], z["allow"]]
    lane = np.c_[proximity, bend["route"], support.max(1), support.sum(1)]
    extra = np.c_[root, z["help"]]
    out = dict(dead=dead[:n], reply=reply[:n], eligible=yes[:n])
    for tag, x in [
        ("base", root),
        ("nav", np.c_[root, lane]),
        ("help", extra),
        ("wrong", np.c_[root, z["fake"]]),
        ("all", np.c_[extra, lane]),
    ]:
        for k, tr, te in folds(b, h["src"]):
            for label, y in [("lost", dead), ("return", reply)]:
                mask = win & (z["allow"] if label == "return" else True)
                rows = i[mask]
                w = tr[:, rows] / np.bincount(r[rows])[r[rows]]
                w *= 500 / w.sum(1, keepdims=True)
                c = fit(x[mask], y[rows], w, 20)
                ix = i < n
                logits = c[te[i[ix]], 0] + (c[te[i[ix]], 1:] * x[ix]).sum(1)
                out[k + tag + label] = expit(logits) * (z["allow"][ix] if label == "return" else 1)
        print(tag, flush=True)
    np.savez(store("survive"), **out)


if __name__ == "__main__":
    main()
