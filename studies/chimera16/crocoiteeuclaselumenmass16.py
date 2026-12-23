"""Group all legal two-kill paths by unordered victim set and sequence role."""

import numpy as np
from crocoiteeuclaselumencap16 import drift
from crocoiteeuclaselumentree16 import ROLE, SPLITS, V, inlet, jolt, load, pairs, paths, store


def index():
    victims = np.r_[V, 10]
    a, b = np.minimum(victims[:, None], victims), np.maximum(victims[:, None], victims)
    code = 11 * a + b
    role = np.zeros((51, 51), int)
    role[:50, 50] = 1 + V // 5
    role[:50, :50] = 3 + 4 * (V[:, None] // 5) + ROLE.argmax(2)
    keys, index = np.unique(code, return_inverse=True)
    eye = np.vstack([np.eye(10), np.zeros(10)])
    indicator = np.maximum(eye[keys // 11], eye[keys % 11])
    return indicator, index.reshape(51, 51) * 11 + role


def main():
    b, z, _, _ = load()
    f = pairs()
    with np.load(drift("clock")) as c:
        q = np.flatnonzero(c["192_live"])
    matrix, bins = index()
    out = dict(matrix=matrix, q=q)
    with (
        np.load(inlet("roll")) as ref,
        np.load(inlet("prior")) as prior,
        np.load(inlet("choice")) as w,
        np.load(jolt("roll")) as net,
    ):
        for split in SPLITS:
            p = paths(b, z, f, ref, net, prior, w, q, split)
            agg = np.stack(
                [np.bincount(bins.ravel(), weights=row.ravel(), minlength=len(matrix) * 11) for row in p]
            ).reshape(len(q), len(matrix), 11)
            del p
            np.testing.assert_allclose(agg.sum(1), net[split + "_guard_roundHalf_law"][q], atol=1e-8)
            death = (net[split + "_guard_roundHalf_first"][q] + net[split + "_guard_roundHalf_second"][q]) @ np.eye(10)[
                V
            ]
            np.testing.assert_allclose(agg.sum(2) @ matrix, death, atol=1e-8)
            out[split] = agg
            print(split)
    np.savez(store("mass"), **out)


if __name__ == "__main__":
    main()
