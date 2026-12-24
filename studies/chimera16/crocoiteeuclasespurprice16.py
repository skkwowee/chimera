"""Train with realized branches. At test sum over both possible continuations of every legal pair."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaserelaycontrol16 import enhance
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurfield16 import G, V, relay, store
from scipy.special import expit


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]
    r = n["r"]
    counts = f["live"].reshape(-1, 2, 5).sum(2)
    a = read("data")
    valid = a["state"] < 5

    trade = a["trade"] > 0
    y = b["win"][src]

    with np.load(store("field")) as field:
        i, j = field["i"], field["j"]
    g, v = G[j], V[j]
    reply = read("reply")
    net = read("choice")
    obs = reply["true"]

    def total(p):
        return np.bincount(i, weights=p)

    access = read("access")
    x = np.c_[f["access"], enhance(n, f), access["route"]]
    out = {}

    def lost(s, tag):
        side = s // 5
        last = counts[i, side] == 1
        m = np.c_[side == 0, side == 1, last & (side == 0), last & (side == 1)] * 1.0
        if tag == "team":
            return m
        return np.c_[m, access[tag][i, s] * (side * 2 - 1)[:, None]]

    for tag in ["team", "cost", "rotate", "straight"]:
        first = lost(v, tag)
        both = first + lost(g, tag)
        observed = np.zeros((len(r), first.shape[1]))
        t = i[obs]
        observed[t] = np.where(trade[t, None], both[obs], first[obs])
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, src] & valid
            te = b[k + "te"][:, src].argmax(0)
            w = fit(np.c_[x, observed], y, tr, 100)[te]
            offset = w[:, 0] + (x * w[:, 1 : 1 + x.shape[1]]).sum(1)

            def value(z, w=w, offset=offset):
                return expit(offset[i] + np.einsum("ij,ij->i", z, w[i, 1 + x.shape[1] :]))

            one = value(first)
            two = value(both)
            out[k + tag + "quiet"] = expit(offset)
            for form in ["team", "sight", "range", "support", "both", "stale", "none"]:
                prob = 0 if form == "none" else reply[k + form]
                payoff = one + prob * (two - one)
                for choice in ["motion", "view", "lag", "swap", "support", "action"]:
                    out[k + tag + form + choice] = total(net[k + choice] * payoff)
        print(tag)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
