"""Replace the identity distribution, preserving the complete joint count law."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagatecover16 import rotate
from crocoiteeuclaseagateprice16 import GROUP
from crocoiteeuclasejadeeval16 import (
    BITS,
    MASK,
    OUT,
    PRED,
    SHAPE,
    SPLITS,
    fit,
    load,
    losses,
    m,
    matched,
    roles,
    score,
    terms,
)


def main():
    b, z, d, plan = load()
    feats, proxy = roles(b, z)
    live = b["alive"]
    idx = np.arange(len(live))
    swap = matched(live, feats["near"][:, :, 0])
    wrong = rotate(live)
    near = feats["near"][:, :, 0] * np.where(np.arange(10) < 5, -1, 1)
    rows = []
    store = {}
    with np.load(MASK) as a, np.load(SHAPE) as sh, np.load(PRED) as prev:
        n, mask = a["n"], a["m"]
        bits = BITS[mask]
        count = bits.reshape(-1, 2, 5).sum(2)
        c = terms(live.reshape(-1, 2, 5).sum(2)[n], count, b["state"][n, 0], "count")
        obs = np.searchsorted(n * 1024 + mask, idx * 1024 + b["y"].any(2) @ (1 << np.arange(10)))
        wide = sh["wide"]
        key = n * 36 + GROUP[mask]
        den = np.bincount(key)[key]

        def pool(v):
            return np.bincount(n, weights=v, minlength=len(live))

        def ratio(log):
            weight = np.exp(np.einsum("ij,ij->i", bits, log[n]))
            return weight * den / np.bincount(key, weights=weight)[key]

        def state(p):
            return p[n, 0] + np.einsum("ij,ij->i", c, p[n, 1:4])

        def shuffled(perm):
            alt = np.sum(bits * (1 << perm[n]), axis=1).astype(int)
            j = np.searchsorted(n * 1024 + mask, n * 1024 + alt)
            assert (n[j] == n).all() and (mask[j] == alt).all()
            return j

        laws = {
            "exposure": ratio(np.log(proxy.clip(1e-8))),
            "sharp": ratio(2 * np.log(proxy.clip(1e-8))),
            "distance": ratio(6 * near),
            "far": ratio(-6 * near),
        }
        moves = {"swap": shuffled(swap), "wrong": shuffled(wrong)}
        for split in SPLITS:
            w = a[split + "_instant"]
            uniform = a[split + "_uniform"]
            laws0 = {k: v * uniform for k, v in laws.items()}
            laws0.update({k: w[j] for k, j in moves.items()})
            laws0.update(instant=w, uniform=uniform, pad=a[split + "_pad"])
            base = prev[split + "_base"]
            p = fit(b, split, wide, obs, np.zeros((len(live), 0)))
            q = m.expit(state(p) + np.einsum("ij,ij->i", wide, p[n, 4:]))
            val = {}
            for name, law in laws0.items():
                np.testing.assert_allclose(np.bincount(key, weights=law), np.bincount(key, weights=w), atol=1e-8)
                prob = (base + pool((law - uniform) * q)).clip(0, 1)
                if name == "instant":
                    np.testing.assert_allclose(prob, prev[split + "_agate"])
                dead = np.stack([pool(law * v) for v in bits.T], 1)
                store[split + "_" + name] = prob
                val[name] = np.c_[losses(b["win"], prob), ((dead - b["y"].any(2)) ** 2).sum(1)]
            for ref in ("uniform", "instant", "sharp"):
                score(rows, d, {"all": plan["all"]}, split, "proxy", val, ["win", "log", "dead"], ref)
            print(split)
    np.savez(OUT / "crocoiteeuclasejadeproxy-local.npz", **store)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejadeproxy.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
