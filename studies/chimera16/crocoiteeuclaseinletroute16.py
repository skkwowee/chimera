"""Integrate helper models over legal first kills and compare to the pooled pair model."""

import numpy as np
from crocoiteeuclaseinlethelper16 import ALLOW, SPLITS, TAGS, T, bank, context, data, load, store
from crocoiteeuclaseinletroll16 import aggregate, allocate, blocks, hinge


def main():
    b, z, _, _ = load()
    f = data()
    field = dict(blocks(b, z, f))["turn"]
    h = bank()
    out = {}
    with (
        np.load(store("prior")) as prior,
        np.load(store("choice")) as old,
        np.load(store("helper")) as fit,
        np.load(hinge("fuse")) as ref,
    ):
        r, j = prior["row"], prior["first"]
        folds = {s: b[s + "_te"].argmax(0) for s in SPLITS}
        ws = dict(fit)
        predictions = {k: np.zeros((len(r), 25), np.float32) for k in fit}
        for start in range(0, len(r), 1024):
            sl = slice(start, start + 1024)
            ix = r[sl]
            legal = f["mask"][ix][:, T] & ALLOW[j[sl]][:, T]
            fields = context(h, ix, j[sl])
            for split in SPLITS:
                for name, x in fields.items():
                    key = split + "_" + name
                    w = ws[key][folds[split][ix]]
                    p = np.exp(np.einsum("ijk,ik->ij", x, w)) * legal
                    predictions[key][sl] = p / p.sum(1, keepdims=True).clip(1e-20)
        for split in SPLITS:
            key = split + "_"
            first = ref[key + "turn_first"]
            mass = prior[key + "turn_mass"]
            direction = prior[key + "direction"]
            pooled = allocate(f, r, j, field, old[key + "turn"][folds[split]])
            for name in TAGS:
                q = predictions[key + name].astype(float)
                q /= q.sum(1, keepdims=True).clip(1e-20)
                for tag, p in [(name, q), (name + "Mix", 0.5 * (pooled + q))]:
                    second, law = aggregate(r, j, first, mass, p, direction)
                    out[key + tag + "_second"] = second
                    out[key + tag + "_law"] = law
            print(split)
    np.savez(store("route"), **out)


if __name__ == "__main__":
    main()
