"""Build every live potential responder given an ordered pair. Targets are separate."""

import numpy as np
from crocoiteeuclasehankdistill16 import read, weave
from crocoiteeuclasetwillstate16 import ply, store


def main():
    h = read("data", weave)
    s = read("state", store)
    nav = read("nav", ply)
    i, u, v = h["i"], h["u"], h["v"]
    x = h["x"]
    live = x[:, -1, :, 0] > 0
    ids = np.arange(10)
    pair, j = np.where(live[i] & (ids // 5 == v[:, None] // 5) & (ids != v[:, None]))
    key = i * 100 + u * 10 + v
    r = i[pair]
    enemy = u[pair]
    ally = v[pair]
    edge = np.searchsorted(key, r * 100 + j * 10 + enemy)
    np.testing.assert_array_equal(key[edge], r * 100 + j * 10 + enemy)
    dist = np.exp(-nav["route"][edge, -1] / 1000)
    prior = np.exp(-nav["route"][edge, 0] / 1000)
    gap = np.linalg.norm(x[r, -1, j, 2:5] - x[r, -1, ally, 2:5], axis=1)
    speed = np.linalg.norm(x[r, -1, j, 2:5] - x[r, 0, j, 2:5], axis=1)
    role = np.c_[x[r, -1, j, 0] / 100, h["gear"][r, j], np.exp(-gap / 640), speed / 128, dist, dist - prior]
    actual = (s["state"][r] > 0) & (enemy == s["a"][r]) & (ally == s["v"][r])
    y = actual & s["reply"][r] & (j == s["responder"][r])
    np.testing.assert_array_equal(np.bincount(r, weights=y, minlength=len(live)), s["reply"])
    # Rotate only within the candidate set, keeping the fallen teammate excluded.
    first = np.r_[0, np.flatnonzero(np.diff(pair)) + 1]
    swap = np.arange(len(j)) + 1
    swap[np.r_[first[1:] - 1, len(j) - 1]] = first
    np.testing.assert_array_equal(pair, pair[swap])
    print(len(j), sum(actual), sum(y), sum(y & (j != j[swap])))
    np.savez(store("rescue"), pair=pair, j=j, edge=edge, role=role, actual=actual, y=y, swap=swap)


if __name__ == "__main__":
    main()
