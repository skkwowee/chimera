"""Separate revised retrieval probability from allocation among living T players."""

import numpy as np
import pandas as pd
from crocoiteeuclaseirischase16 import FILE, OUT, SPLITS, data
from crocoiteeuclasejadeeval16 import score
from crocoitefeedscore16 import first, units


def main():
    b, z, d, active, path = data()
    rows = []
    with np.load(FILE) as f:
        for h in (0, 16, 32):
            k = str(h) + "_"
            ix = f[k + "ix"]
            live = f[k + "live"]
            y = f[k + "y"]
            picked = y.any(1)
            s = path["s"][ix]
            ids, r = np.unique(z["r"][s], return_inverse=True)
            t = z["t"][s]
            age = path["age"][ix]
            init = np.zeros(len(ix), bool)
            init[first(r, t, r >= 0, t)] = True
            unique = np.unique(np.c_[r[picked], t[picked] + path["lag"][ix[picked]]], axis=0)
            print(h, len(unique), len(ix), picked.sum())
            plan = units(dict(r=ids), r, dict(all=r >= 0, first=init, fresh=age == 0, prior=age > 0))
            known = units(dict(r=ids), r, dict(choice=picked & (live.sum(1) > 1)))
            for split in SPLITS:
                key = k + split + "_"
                move = f[key + "move"]

                def norm(v):
                    return v / v.sum(1, keepdims=True).clip(1e-12)

                prob = move.sum(1, keepdims=True)
                scores = {}
                conditional = {}
                for name in ("move", "face", "wrong", "contact", "stale", "direct"):
                    if key + name not in f:
                        continue
                    other = f[key + name]
                    q = norm(other)
                    fixed = prob * q
                    mass = other.sum(1, keepdims=True) * norm(move)
                    scores[name] = np.c_[((fixed - y) ** 2).sum(1), ((mass - y) ** 2).sum(1)]
                    conditional[name] = np.c_[((q - y) ** 2).sum(1), -np.log((q * y).sum(1).clip(1e-12))]
                score(rows, d, plan, split, "fix" + str(h), scores, ["identity", "mass"], "move")
                score(rows, d, known, split, "pick" + str(h), conditional, ["identity", "log"], "move")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseirisidentity.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
