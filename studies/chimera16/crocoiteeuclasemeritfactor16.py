"""Partition the Lumen update into count, sides and individual attribution."""

import numpy as np
from crocoiteeuclasejoltwin16 import SIDE
from crocoiteeuclaselumencap16 import OUT, SPLITS
from crocoiteeuclaselumencap16 import store as lumen
from scipy.special import logit


def store(name):
    return OUT / ("crocoiteeuclasemerit" + name + "-local.npz")


def groups(matrix):
    count = matrix.sum(1).astype(int)
    side = matrix[:, :5].sum(1).astype(int)
    return np.eye(3)[count], np.eye(9)[count * 3 + side]


def factor(a, b, g):
    return (np.divide(b @ g, a @ g, out=np.ones_like(a @ g), where=(a @ g) > 0)) @ g.T


def partition(p, matrix, target):
    a = p.sum(2)
    base = a @ matrix
    change = logit(target.clip(0.0001, 0.9999)) - logit(base.clip(0.0001, 0.9999))
    delta = change.clip(-4, 4) @ matrix.T
    w = np.exp(0.5 * delta)
    w /= (w * a).sum(1, keepdims=True)
    b = a * w
    count, side = groups(matrix)
    c = factor(a, b, count)
    s = factor(a, b, side)
    return a, w, c, s


def main():
    with (
        np.load(lumen("mass")) as bank,
        np.load(lumen("risk")) as risk,
        np.load(lumen("tree")) as tree,
        np.load(lumen("net")) as net,
        np.load(lumen("wide")) as wide,
    ):
        m = bank["matrix"]
        q = bank["q"]
        ix = np.searchsorted(q, tree["q"])
        valid = q[ix] == tree["q"]
        ix = ix[valid]
        slot = tree["i"][valid]
        sets, idmap = np.unique(m, axis=0, return_inverse=True)
        out = dict(q=q, sets=sets)
        for split in SPLITS:
            k = split + "_"
            p = bank[split]
            target = np.zeros((len(q), 10))
            target[np.searchsorted(q, risk["row"]), risk["slot"]] = risk[k + "now_cap"]
            target[ix, tree["h"][valid]] = net[k + "aim"][slot, 0]
            target[ix, tree["g"][valid]] = net[k + "aim"][slot, 1]
            a, w, c, s = partition(p, m, target)
            count, side = groups(m)
            for tag, weight in (
                ("base", np.ones_like(w)),
                ("full", w),
                ("count", c),
                ("teams", s),
                ("given", w / c),
                ("identity", w / s),
                ("balance", s / c),
                ("noside", w * c / s),
            ):
                b = a * weight
                law = np.einsum("ij,ijk->ik", weight, p)
                mass = b @ np.eye(len(sets))[idmap]
                np.testing.assert_allclose(mass.sum(1), 1, atol=1e-8)
                np.testing.assert_allclose(law @ SIDE, (mass @ sets) @ np.repeat([-1, 1], 5), atol=1e-8)
                if tag in ("given", "balance", "identity"):
                    np.testing.assert_allclose(b @ count, a @ count, atol=1e-8)
                if tag == "identity":
                    np.testing.assert_allclose(b @ side, a @ side, atol=1e-8)
                if tag == "full":
                    np.testing.assert_allclose(law, wide[k + "mixaim50_law"], atol=1e-8)
                    np.testing.assert_allclose(mass @ sets, wide[k + "mixaim50_death"], atol=1e-8)
                out[k + tag + "_mass"] = mass
                out[k + tag + "_law"] = law
            print(split)
    np.savez(store("factor"), **out)


if __name__ == "__main__":
    main()
