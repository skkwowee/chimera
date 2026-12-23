"""Evaluate conditional casualty identities and projected resource losses without revealing the future."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcbranch16 import G
from crocoiteeuclasebowlaw16 import LOOK, C, V, order
from crocoiteeuclasebowprice16 import SPLITS, B, I, J, blur, load, observed, path, resources, rotate, store, truth
from crocoiteeuclasezephyrscore16 import OUT, score, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    y = observed(b)
    groups = units(dict(r=ids), r, dict(all=keep))
    victim, gun, _, two, _ = order(b)
    pair = two[:, None] & (victim[:, 1, None] == V) & (gun[:, 1, None] == G)
    eye = np.eye(11)
    first = eye[I]
    second = eye[J]
    loss = (first + second)[:, :10]
    v, _ = resources(b, z, 32)
    signed = v * np.where(np.arange(10) < 5, 1, -1)[None, :, None]
    perm = np.c_[rotate(b["alive"]), np.full(len(y), 10)]
    rows = []
    with np.load(store("law")) as net:
        for split in SPLITS:
            key = split + "_"
            probs = {k: net[key + k] for k in ("cue", "roster", "motion", "stale", "shuffle")}
            p = probs["cue"]
            probs["flat"] = blur(p)
            ix = LOOK[C, perm[:, I], perm[:, J]]
            assert (ix >= 0).all()
            probs["wrong"] = np.take_along_axis(p, ix, 1)
            np.testing.assert_allclose(probs["wrong"] @ B, p @ B)
            vals = {}
            cost = {}
            for name, q in probs.items():
                delta = q - np.eye(len(C))[y]
                kit = np.einsum("ij,ijk->ik", delta @ loss, signed)
                vals[name] = np.c_[
                    (delta**2).sum(1),
                    ((delta @ first) ** 2).sum(1),
                    ((delta @ second) ** 2).sum(1),
                    ((delta @ loss) ** 2).sum(1),
                    kit**2,
                ]
                if name in ("flat", "wrong"):
                    continue
                pred = net[key + name + "_second"]
                diff = pred - pair
                cost[name] = np.c_[
                    (diff**2).sum(1) + diff.sum(1) ** 2, ((diff @ eye[G]) ** 2).sum(1) + diff.sum(1) ** 2
                ]
            score(
                rows,
                d,
                groups,
                split,
                "slots",
                vals,
                ["exact", "first", "second", "survival", "health", "armor", "gear"],
                "cue",
            )
            score(rows, d, groups, split, "follow", cost, ["pair", "shooter"], "cue")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebowscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
