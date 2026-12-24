"""Marginalize first encounter and reply into a nine-state two-second casualty forecast."""

import numpy as np
from crocoiteeuclasearlesfit16 import data, folds, path, read, weave
from crocoiteeuclasearleslink16 import scenarios, shares
from crocoiteeuclaselyonlink16 import bank
from crocoiteeuclaselyonprice16 import branch
from crocoiteeuclasewanelaw16 import S, losses
from crocoiteeuclaseweftinfluence16 import cant


def empirical(tr, te, r, count, observed, category):
    # Pool every transition with other reads of the same event type.
    w = tr / np.bincount(r)[r]
    group = (count[:, 0].clip(max=3) - 1) * 3 + count[:, 1].clip(max=3) - 1
    groups = int(category.max()) + 1
    labels = group * groups * 9 + category * 9 + observed
    table = np.array([np.bincount(labels, m, minlength=81 * groups) for m in w]).reshape(len(w), 9, groups, 9)
    prior = table.sum(1)
    assert (prior.sum(2) > 0).all()
    prior /= prior.sum(2, keepdims=True)
    allowed = (S[None, :, :] <= count[:, None, :]).all(2)
    p = (table[te, group] + 10 * prior[te]) * allowed[:, None]
    assert p.sum(2).min() > 0
    return p / p.sum(2, keepdims=True)


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bank()
    z = shares()
    direct = read("team", cant)
    size = len(src)
    count = f["live"].reshape(-1, 2, 5).sum(2)
    obs = losses(f, 128) @ np.array([3, 1])
    category = np.where(a["yes"], 1 + 4 * (a["dt"] > 32) + 2 * (a["victim"] >= 5) + (a["reply"] <= 128), 0)[:size]
    assert (obs[category > 0] > 0).all()
    out = {}
    for k, tr, te in folds(b, src):
        t = empirical(tr, te, n["r"], count, obs, category)
        for name, q, p, rate in scenarios(a, k, pack, z):
            probs = branch(a, q, p, rate, size)
            dist = np.einsum("ij,ijk->ik", probs, t)
            out[k + name] = dist
            if name == "diagonal":
                # Negative controls preserve mass and remove only conditional information.
                for tag, group in [
                    ("side", [0, 1, 2, 1, 2, 3, 4, 3, 4]),
                    ("trade", [0, 1, 1, 2, 2, 3, 3, 4, 4]),
                    ("time", [0, 1, 2, 3, 4, 1, 2, 3, 4]),
                    ("event", [0, 1, 1, 1, 1, 1, 1, 1, 1]),
                ]:
                    mapping = np.eye(max(group) + 1)[group]
                    reduced = empirical(tr, te, n["r"], count, obs, np.asarray(group)[category])
                    out[k + tag] = np.einsum("ij,ijk->ik", probs @ mapping, reduced)
        out[k + "cant"] = direct[k + "one"]
        print(k, flush=True)
    for x in out.values():
        np.testing.assert_allclose(x.sum(1), 1, atol=1e-6)
        assert x.min() >= -1e-7
    np.savez(path("bridge"), **out)


if __name__ == "__main__":
    main()
