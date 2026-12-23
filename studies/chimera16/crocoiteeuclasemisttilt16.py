"""Reweight distinct-victim subsets using changes in held-out marginal death odds."""

import numpy as np
from crocoiteeuclaseagateprice16 import BITS, GROUP, MASK, terms
from crocoiteeuclasegalerace16 import FILE as PRICE
from crocoiteeuclasejadescale16 import shift
from crocoiteeuclaselarchprice16 import GALE
from crocoiteeuclasemistnet16 import DATA, OUT, SPLITS, load
from crocoiteeuclasemistnet16 import FILE as NET
from scipy.special import expit, logit

FILE = OUT / "crocoiteeuclasemisttilt-local.npz"


def main():
    b, z, d, _ = load()
    live = b["alive"]
    size = live.reshape(-1, 2, 5).sum(2)
    grid = np.indices((6, 6)).reshape(2, -1).T
    c = terms(size[:, None], np.minimum(grid[None], size[:, None]), b["state"][:, 0, None], "count")
    out = {}
    with np.load(DATA) as a, np.load(NET) as f, np.load(MASK) as g, np.load(PRICE) as price, np.load(GALE) as ref:
        q, p = a["q"], a["p"]
        n, mask = g["n"], g["m"]
        print(len(n))
        bits = BITS[mask].astype(float)
        indices = n * 36 + GROUP[mask]

        def pool(weights):
            return np.bincount(indices, weights=weights, minlength=len(live) * 36).reshape(-1, 36)

        def odds(prob):
            x = np.zeros(live.shape)
            x[q, p] = logit(prob.clip(1e-6, 1 - 1e-6))
            return x

        for split in SPLITS:
            k = split + "_"
            anchor = ref[k + "spread_scaled"]
            base = ref[k + "spread_count"]
            x = price[k + "spread_count"]
            table = expit(x[:, :1] + np.einsum("ijk,ik->ij", c, x[:, 1:]))
            w = g[k + "instant"]
            pmf = pool(w)
            np.testing.assert_allclose((pmf * table).sum(1), base, atol=1e-7)

            def pack(name, weights, k=k, anchor=anchor, table=table, base=base):
                joint = pool(weights)
                np.testing.assert_allclose(joint.sum(1), 1, atol=1e-7)
                out[k + name + "_counts"] = joint
                out[k + name + "_win"] = shift(anchor, (joint * table).sum(1), base, 1)
                out[k + name + "_risk"] = np.stack(
                    [np.bincount(n, weights=weights * bits[:, j]) for j in range(10)], 1
                )[q, p]

            pack("gale", w)

            def normalize(v):
                return v / np.bincount(n, weights=v)[n]

            def energy(a):
                return np.einsum("ij,ij->i", bits, a[n])

            def get(name, k=k):
                return odds(f[k + "death_" + name])

            for name, source, target in [
                ("view", "base", "view"),
                ("motion", "view", "move"),
                ("cue", "move", "cue"),
                ("support", "cue", "support"),
                ("wrong", "cue", "wrong"),
                ("prior", "cue", "prior"),
                ("fire", "support", "shot"),
                ("peer", "support", "peer"),
                ("old", "support", "old"),
                ("events", "support", "events"),
                ("angle", "events", "full"),
                ("full", "cue", "full"),
                ("rich", "view", "full"),
            ]:
                delta = energy(get(target) - get(source))
                pack(name, normalize(w * np.exp(delta)))
                if name in ("full", "rich", "fire", "support"):
                    pack(name + "half", normalize(w * np.exp(0.5 * delta)))
            for key in ("view", "full"):
                pack("independent" + key, normalize(np.exp(energy(get(key)))))
            print(split)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
