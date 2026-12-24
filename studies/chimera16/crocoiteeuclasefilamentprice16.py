"""Integrate observed-at-read pair attributes over all possible first-death identities."""

import numpy as np
from crocoiteeuclasefilamentfit16 import data, expit, fit, folds, labels, read, risk, store, weave


def roles(h, z):
    state = z["state"]
    sign = np.where(h["u"] < 5, 1.0, -1.0)
    # Side of shooter is already priced. These blocks share role effects across teams.
    for tag, x in [
        ("shooter", state[:, 5:10]),
        ("victim", state[:, 10:15]),
        ("both", state[:, 5:15]),
        ("watch", np.c_[state[:, 5:15], z["help"][:, :3]]),
    ]:
        yield tag, x * sign[:, None]


def main():
    b, *_ = data()
    h = read("data", weave)
    z = read("features", weave)
    i, u, v = h["i"], h["u"], h["v"]
    yes, t, a, j = labels(h)
    hit = yes[i] & (u == a[i]) & (v == j[i])
    r = h["r"]
    n = int(h["size"])
    q = i < n
    x = dict(risk(h, z))["now"]
    f = read("fit", store)
    p = read("pair", store)
    np.testing.assert_array_equal(p["y"], hit[q])
    ix = np.r_[0, np.flatnonzero(np.diff(i[q])) + 1]
    out = {}
    for name, role in roles(h, z):
        side = np.c_[yes & t, yes & ~t]
        obs = np.zeros((len(r), role.shape[1]))
        obs[i[hit]] = role[hit]
        design = np.c_[x, side, obs]
        for k, tr, te in folds(b, h["src"]):
            w = tr / np.bincount(r)[r]
            w *= 500 / w.sum(1, keepdims=True)
            c = fit(design, h["win"], w, 3)[te[:n]]
            off = c[:, 0] + (c[:, 1 : 1 + x.shape[1]] * x[:n]).sum(1)
            cost = c[:, 1 + x.shape[1] :]
            val = expit(off[i[q]] + cost[i[q], (u[q] >= 5).astype(int)] + (role[q] * cost[i[q], 2:]).sum(1))
            mass = f[k + "nowmass"]
            for tag in ["motion", "now", "wrong", "help"]:
                prob = p[k + tag] * mass[i[q], 1 + (u[q] >= 5).astype(int)]
                out[k + name + tag] = expit(off) * mass[:, 0] + np.add.reduceat(prob * val, ix)
        print(name, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
