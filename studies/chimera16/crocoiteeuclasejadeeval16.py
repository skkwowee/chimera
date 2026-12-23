"""Identity-only price shifts, direct controls and proximity-matched derangements."""

from itertools import permutations

import numpy as np
import pandas as pd
from crocoiteeuclaseagatecover16 import rotate
from crocoiteeuclaseagateprice16 import BITS, MASK, fit, losses, score
from crocoiteeuclaseagateshape16 import FILE as SHAPE
from crocoiteeuclasejaderole16 import FILE, OUT, SPLITS, load, m, roles, terms

PRED = OUT / "crocoiteeuclasejadeeval-local.npz"


def matched(live, key):
    p = np.tile(np.arange(10), (len(live), 1))
    for offset in (0, 5):
        mask = live[:, offset : offset + 5] @ (1 << np.arange(5))
        for k in np.unique(mask):
            ids = np.flatnonzero(mask == k)
            slots = np.flatnonzero(k & (1 << np.arange(5))) + offset
            if len(slots) < 2:
                continue
            options = np.array([v for v in permutations(slots) if np.all(v != slots)])
            cost = ((key[ids[:, None, None], options] - key[ids[:, None, None], slots]) ** 2).sum(2)
            p[ids[:, None], slots] = options[cost.argmin(1)]
    np.testing.assert_array_equal(np.sort(p, axis=1), np.tile(np.arange(10), (len(live), 1)))
    assert np.all(np.take_along_axis(live, p, axis=1) == live)
    return p


def variants(b, z):
    feats, proxy = roles(b, z)
    live = b["alive"]
    idx = np.arange(len(live))
    swap = matched(live, feats["near"][:, :, 0])
    wrong = rotate(live)
    with np.load(MASK) as a, np.load(FILE) as model, np.load(SHAPE) as sh:
        n, mask = a["n"], a["m"]
        bits = BITS[mask]
        count = bits.reshape(-1, 2, 5).sum(2)
        c = terms(live.reshape(-1, 2, 5).sum(2)[n], count, b["state"][n, 0], "count")
        obs = np.searchsorted(n * 1024 + mask, idx * 1024 + b["y"].any(2) @ (1 << np.arange(10)))
        wide = sh["wide"]
        for split in SPLITS:

            def get(k, split=split):
                return model[split + "_" + k]

            w = a[split + "_instant"]
            delta = w - a[split + "_uniform"]

            def pool(v):
                return np.bincount(n, weights=v, minlength=len(live))

            def state(p):
                return p[n, 0] + np.einsum("ij,ij->i", c, p[n, 1:4])

            base = pool(m.expit(state(get("base"))) * w)
            p = fit(b, split, wide, obs, np.zeros((len(live), 0)))
            agate = pool(delta * m.expit(state(p) + np.einsum("ij,ij->i", wide, p[n, 4:])))
            pred = dict(base=base, agate=base + agate, bare=m.expit(get("bare")[:, 0]))
            for key, v in feats.items():
                x = get("direct_" + key)
                direct = np.einsum("ij,ijk,ik->i", proxy, v, x[:, 1:])
                pred["direct_" + key] = m.expit(x[:, 0] + direct)
                p = get(key)
                logit = state(p)
                unit = np.einsum("ijk,ik->ij", v, p[:, 4:])
                for name, u in [("", unit), ("swap_", unit[idx[:, None], swap]), ("wrong_", unit[idx[:, None], wrong])]:
                    q = m.expit(logit + np.einsum("ij,ij->i", bits, u[n]))
                    pred[name + key] = base + pool(q * delta)
                    if not name:
                        pred["pad_" + key] = base + pool(q * (a[split + "_pad"] - a[split + "_uniform"]))
                        pred["full_" + key] = pool(q * w)
            yield split, {k: v.clip(0, 1) for k, v in pred.items()}


def main():
    b, z, d, plan = load()
    rows = []
    out = {}
    for split, pred in variants(b, z):
        out.update({split + "_" + k: v for k, v in pred.items()})
        costs = {k: losses(b["win"], v) for k, v in pred.items()}
        for ref in ("base", "agate", "bare"):
            score(rows, d, {"all": plan["all"]}, split, "role", costs, ["win", "log"], ref)
        print(split)
    np.savez(PRED, **out)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejadeeval.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
