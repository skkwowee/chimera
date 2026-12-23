"""Allocate a fixed amount of continuation probability across first encounters."""

import numpy as np
from crocoiteeuclaseglintalign16 import offset
from crocoiteeuclaseinletroll16 import SPLITS, aggregate, allocate, blocks, data, hinge, load, store

TAGS = ("stock", "tempo", "reach", "sight", "sync", "wrong", "uniform", "carry")


def main():
    b, z, _, _ = load()
    f = data()
    field = dict(blocks(b, z, f))["turn"]
    out = {}
    with (
        np.load(store("prior")) as prior,
        np.load(store("choice")) as old,
        np.load(store("continue")) as fit,
        np.load(hinge("fuse")) as ref,
    ):
        r, j = prior["row"], prior["first"]
        for split in SPLITS:
            key = split + "_"
            first = ref[key + "turn_first"]
            target = ref[key + "turn_second"].sum(1)
            direction = prior[key + "direction"]
            pooled = allocate(f, r, j, field, old[key + "turn"][b[split + "_te"].argmax(0)])
            for name in TAGS:
                if name == "uniform":
                    p = 0.5 * (fit[key + "stock"] > 0)
                elif name == "carry":
                    p = np.zeros_like(first)
                    p[r, j] = prior[key + "glint_mass"] / ref[key + "glint_first"][r, j].clip(1e-20)
                    p = p.clip(0, 1)
                else:
                    p = fit[key + name]
                weights = offset(first, p, target)
                mass = first[r, j] * weights[r, j]
                second, law = aggregate(r, j, first, mass, pooled, direction)
                np.testing.assert_allclose(second.sum(1), target, atol=1e-8)
                out[key + name + "_second"] = second
                out[key + name + "_law"] = law
                out[key + name + "_post"] = weights
            print(split)
    np.savez(store("assign"), **out)


if __name__ == "__main__":
    main()
