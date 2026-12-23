"""Reconstruct Hinge's conditional branches and pack legal second matchups."""

import numpy as np
from crocoiteeuclaseglintalign16 import branch, design, foam, offset
from crocoiteeuclasehingeduel16 import store as hinge
from crocoiteeuclaseinletchoice16 import ALLOW, SPLITS, R, T, data, load, store


def main():
    b, _, _, _ = load()
    f = data()
    x = design(f, "sensors")
    r, j = np.where(f["mask"])
    legal = f["mask"][r] & ALLOW[j]
    assert np.array_equal(legal[:, T], legal[:, R])
    out = dict(row=r, first=j)
    with np.load(hinge("fuse")) as ref, np.load(foam("joint")) as weights, np.load(foam("time")) as time:
        for split in SPLITS:
            key = split + "_"
            w = weights[key + "sensors_after"][b[key + "te"].argmax(0)]
            q = branch(x, w, f["mask"], r, j, time[key + "response"])
            assert not q[~legal].any()
            prob = np.zeros_like(f["mask"], float)
            prob[r, j] = q.sum(1)
            mass = q[:, T] + q[:, R]
            out[key + "direction"] = q[:, T] / mass.clip(1e-25)
            out[key + "match"] = mass / prob[r, j, None].clip(1e-25)
            for name in ("turn", "glint"):
                k = key + name + "_"
                first = ref[k + "first"]
                target = ref[k + "second"].sum(1)
                post = offset(first, prob, target)
                scale = first[r, j] * post[r, j] / prob[r, j].clip(1e-20)
                second = np.zeros_like(first)
                np.add.at(second, r, q * scale[:, None])
                np.testing.assert_allclose(second, ref[k + "second"], atol=1e-8)
                out[k + "mass"] = first[r, j] * post[r, j]
            print(split)
    np.savez(store("prior"), **out)


if __name__ == "__main__":
    main()
