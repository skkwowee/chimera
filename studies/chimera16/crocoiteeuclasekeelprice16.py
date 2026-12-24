"""Integrate fold-specific outcome estimates over the identity of the next casualty."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasekeelclock16 import data, designs, folds, impact, loom, margins, read, store
from scipy.special import expit


def values(a, z):
    live = a["live"]
    n = len(live)
    erase = np.eye(11, dtype=bool)[:, :10][None] & live[:, None, :]
    keep = live[:, None] & ~erase
    count = keep.reshape(n, 11, 2, 5).sum(3)
    delta = erase.reshape(n, 11, 2, 5).sum(3)
    wiped = count == 0
    base = np.concatenate([delta, wiped], 2)
    yield "side", base
    m = margins(a)
    best = m.max(1)
    _, lost = impact(m)
    drop = np.c_[lost, np.zeros(n)]
    locked = (best >= 0)[:, None] & (np.where(keep, m[:, None], -90).max(2) < 0)
    yield "kit", np.concatenate([base, drop[:, :, None], locked[:, :, None]], 2)
    reach = np.exp(-a["path"][:, -1] / 900)
    hp = z["x"][:, -1, :, 0] / 100
    cost = (erase * (reach + hp)[:, None]).reshape(n, 11, 2, 5).sum(3)
    yield "full", np.concatenate([base, drop[:, :, None], locked[:, :, None], cost], 2)


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", loom)
    a = read("access", store)
    risk = read("risk", store)
    i = z["i"]
    y = b["win"][src[i]]
    observed = np.where(risk["target"].any(1), risk["target"].argmax(1), 10)
    row = np.arange(len(i))
    out = {}
    for name, x in designs(a, z):
        if name not in ["route", "holder"]:
            continue
        for tag, block in values(a, z):
            for k, tr, te in folds(b, src):
                train = tr[:, i] & ~risk["multiple"]
                w = fit(np.c_[x, block[row, observed]], y, train, 8)[te[i]]
                cut = x.shape[1] + 1
                off = w[:, 0] + (x * w[:, 1:cut]).sum(1)
                out[k + name + tag] = expit(off[:, None] + np.einsum("ijk,ik->ij", block, w[:, cut:]))
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
