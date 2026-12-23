"""Reconcile two risks with the legal branch probabilities, including no-event mass."""

import numpy as np
from crocoiteeuclaselumentree16 import SIDE, SPLITS, V, store

STATES = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


def project(p, risk, both=None):
    # Keep the 2x2 odds ratio. This is the minimum relative entropy projection.
    x, y = risk.T
    lo = (x + y - 1).clip(0)
    hi = np.minimum(x, y)
    if both is None:
        for _ in range(56):
            z = 0.5 * (lo + hi)
            test = z * (1 - x - y + z) * p[:, 1] * p[:, 2] < (x - z) * (y - z) * p[:, 0] * p[:, 3]
            lo = np.where(test, z, lo)
            hi = np.where(test, hi, z)
        z = (lo + hi) / 2
    else:
        z = both.clip(lo, hi)
    out = np.c_[1 - x - y + z, x - z, y - z, z].clip(0)
    fixed = p.min(1) < 1e-10
    out[fixed] = p[fixed]
    np.testing.assert_allclose(out[~fixed] @ STATES, risk[~fixed], atol=1e-9)
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-9)
    return out


def variants(k, p, i, cap, net):
    base = p @ STATES
    yield "base", p
    np.testing.assert_allclose(project(p, base), p, atol=1e-8)
    for name in ("visible", "range", "age"):
        yield "old" + name, project(p, 0.5 * (base + cap[k + name][i]))
    for name in ("aim", "wrong", "range", "lag", "full", "lean", "duel", "move", "age", "axis", "ready"):
        x = net[k + name][i, :2]
        yield name, project(p, (base + x) / 2)
        if name in ("aim", "lean", "range", "full"):
            yield name + "All", project(p, x)
        if name == "aim":
            yield "victim", project(p, np.c_[0.5 * (base[:, 0] + x[:, 0]), base[:, 1]])
            yield "shooter", project(p, np.c_[base[:, 0], 0.5 * (base[:, 1] + x[:, 1])])
            yield "both", project(p, 0.5 * (base + x), 0.5 * (p[:, 3] + cap[k + "both"][i]))


def main():
    out = {}
    with np.load(store("tree")) as tree, np.load(store("net")) as net, np.load(store("cap")) as cap:
        i = tree["i"]
        for split in SPLITS:
            k = split + "_"
            fields = {key: tree[k + key] for key in ("first", "second", "law")}
            p = fields["law"].sum(2)
            for name, x in variants(k, p, i, cap, net):
                weight = x / np.where(p > 0, p, 1)
                assert not (x[p == 0] > 0).any()
                vals = {key: (a * weight[:, :, None]).sum(1) for key, a in fields.items()}
                deaths = (vals["first"] + vals["second"]) @ np.eye(10)[V]
                assert deaths.max() <= 1 + 1e-8
                np.testing.assert_allclose(vals["law"].sum(1), 1, atol=1e-8)
                np.testing.assert_allclose(vals["law"] @ SIDE, deaths[:, 5:].sum(1) - deaths[:, :5].sum(1), atol=1e-8)
                r = np.arange(len(i))
                np.testing.assert_allclose(np.c_[deaths[r, tree["h"]], deaths[r, tree["g"]]], x @ STATES, atol=1e-8)
                for tag, a in vals.items():
                    out[k + name + "_" + tag] = a
            print(split, (p.min(1) < 1e-10).sum())
    np.savez(store("tilt"), **out)


if __name__ == "__main__":
    main()
