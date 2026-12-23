"""Price changing the direction of a second matchup while holding both encounters fixed."""

import numpy as np
from crocoiteeuclaseinletorient16 import fields
from crocoiteeuclaseinletroll16 import SPLITS, G, T, V, aggregate, allocate, blocks, data, hinge, load, store
from scipy.special import expit


def main():
    b, z, _, _ = load()
    f = data()
    field = dict(blocks(b, z, f))["turn"]
    features = fields(f)
    out = {}
    with (
        np.load(store("prior")) as prior,
        np.load(store("choice")) as old,
        np.load(store("orient")) as fit,
        np.load(hinge("fuse")) as ref,
    ):
        r, j = prior["row"], prior["first"]
        sign = np.where(G[j, None] < 5, 1.0, -1.0)
        reuse = (G[j, None] == G[T]) | (G[j, None] == V[T])
        for split in SPLITS:
            key = split + "_"
            fold = b[split + "_te"].argmax(0)
            first = ref[key + "turn_first"]
            mass = prior[key + "turn_mass"]
            direction = prior[key + "direction"]
            pooled = allocate(f, r, j, field, old[key + "turn"][fold])
            for name, x in features.items():
                w = fit[key + name][fold]
                logits = np.einsum("ijk,ik->ij", x, w[:, 1:-2]) + w[:, :1]
                p = expit(logits[r] + sign * (w[r, -2, None] + reuse * w[r, -1, None]))
                for tag, prob in ((name, p), (name + "Mix", 0.5 * (p + direction))):
                    second, law = aggregate(r, j, first, mass, pooled, prob)
                    out[key + tag + "_second"] = second
                    out[key + tag + "_law"] = law
            print(split)
    np.savez(store("swing"), **out)


if __name__ == "__main__":
    main()
