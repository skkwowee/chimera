"""Propagate disjoint opponent forecasts without double counting players.
Greedy by predicted contact. All other living players retain their own risk."""

import numpy as np
from crocoiteeuclaseduelcompare16 import FILE as JOINT
from crocoiteeuclaseduelcompare16 import convert, dist
from crocoiteeuclaseduelrisk16 import ACTOR, PAIR, ROOT, odds
from crocoiteeuclaseduelrisk16 import FILE as RISK

FILE = ROOT / "crocoiteeuclaseduelmatch-local.npz"


def rank(f, p, key):
    q, j, u, v = p["q"], p["j"], p["u"], p["v"]
    pair = (4 * q + j) * 100 + 10 * u + v
    flip = np.searchsorted(pair, (4 * q + j) * 100 + 10 * v + u)
    risk = p[key + "full"][:, 0]
    risk = ((risk + risk[flip]) / 2)[u < 5]
    t = f["t"]
    n = len(f["q"])
    left, right = f["u"], f["v"]
    order = np.lexsort((np.arange(len(t)), -risk, t))
    chosen = []
    avail = np.ones(len(t), bool)
    for _ in range(5):
        ix = order[avail[order]]
        first = ix[np.unique(t[ix], return_index=True)[1]]
        best = np.full(n, -1)
        best[t[first]] = first
        chosen.append(best)
        avail &= (left != left[best[t]]) & (right != right[best[t]])
    return np.column_stack(chosen), risk


def propagate(actor, u, v, p, active):
    n = len(actor)
    row = np.arange(n)
    spare = actor.copy()
    total = np.zeros((n, 6, 6))
    total[:, 0, 0] = 1
    for i in range(active.shape[1]):
        use = active[:, i]
        spare[row[use], u[use, i]] = 0
        spare[row[use], v[use, i]] = 0
        probs = np.where(use[:, None], p[:, i], [1.0, 0.0, 0.0, 0.0])
        new = total * probs[:, 0, None, None]
        new[:, :, 1:] += total[:, :, :-1] * probs[:, 1, None, None]
        new[:, 1:] += total[:, :-1] * probs[:, 2, None, None]
        new[:, 1:, 1:] += total[:, :-1, :-1] * probs[:, 3, None, None]
        total = new
    for i, prob in enumerate(spare.T):
        new = total * (1 - prob[:, None, None])
        if i < 5:
            new[:, 1:] += total[:, :-1] * prob[:, None, None]
        else:
            new[:, :, 1:] += total[:, :, :-1] * prob[:, None, None]
        total = new
    np.testing.assert_allclose(total.sum((1, 2)), 1, atol=2e-6)
    return total.astype("f")


def main():
    with np.load(ACTOR) as a, np.load(PAIR) as p, np.load(JOINT) as f, np.load(RISK) as r:
        out = {k: a[k] for k in ("s", "q", "j")}
        n = len(a["q"])
        loc = a["k"], a["u"]
        truth = np.zeros((n, 10), bool)
        truth[loc] = a["dead"]
        out.update(dead=truth, alive=a["hp"] > 0)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            ix, risk = rank(f, p, key)
            np.testing.assert_array_equal(ix[:, 0], r[key + "index"])
            u, v = f["u"][ix], f["v"][ix]
            rnk = risk[ix]
            rnk[ix < 0] = 0
            out[key + "risk"] = rnk
            actor = np.zeros((n, 10))
            actor[loc] = a[key + "full"][:, 4]
            row = np.arange(n)[:, None]
            x, y = actor[row, u], actor[row, v]
            ind = x * y
            low = np.maximum(0, x + y - 1)
            strong = dist(x.ravel(), y.ravel(), (0.25 * ind + 0.75 * low).ravel()).reshape(n, 5, 4)

            def read(mode, key=key, ix=ix, n=n):
                return convert(f[key + mode][ix.ravel()].astype(float)).reshape(n, 5, 4)

            joint = sum(read(k) for k in ("full", "repeat", "a", "b")) / 4
            ratio = joint[:, :, 0] * joint[:, :, 3] / (joint[:, :, 1] * joint[:, :, 2]).clip(1e-10)
            coupled = dist(x.ravel(), y.ravel(), odds(x, y, ratio).ravel()).reshape(n, 5, 4)
            mix = 0.5 * (joint + strong)
            for mode, probs, mask in (
                ("ind", strong, np.zeros_like(ix, dtype=bool)),
                ("one", mix, (ix >= 0) & (np.arange(5) == 0)),
                ("mix", mix, rnk >= 0.1),
                ("high", mix, rnk >= 0.4),
                ("all", mix, ix >= 0),
                ("strong", strong, rnk >= 0.1),
                ("depend", coupled, rnk >= 0.1),
                ("joint", joint, rnk >= 0.1),
                ("freeze", read("freeze"), rnk >= 0.1),
                ("solo", read("solo"), rnk >= 0.1),
                ("single", read("full"), rnk >= 0.1),
            ):
                out[key + "law_" + mode] = propagate(actor, u, v, probs, mask)
            print(split, (rnk >= 0.1).sum(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
