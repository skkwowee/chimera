"""Hindsight only. What outcome information remains if the next events are revealed?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import load_data, losses, price, score, truth, units
from crocoiteeuclaseinletchoice16 import OUT, SPLITS, load, store


def reveal(p, y, labels):
    a = np.eye(max(labels) + 1)[labels]
    # Tiny floor for hindsight conditioning on branches with zero reconciled mass.
    mass = p.clip(1e-12) * ((y @ a) @ a.T)
    return mass / mass.sum(1, keepdims=True).clip(1e-20)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    s, _ = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("roll")) as net:
        for split in SPLITS:
            prices = price(b, split, keep, s, target)
            p = net[split + "_turn_law"]
            vals = {}
            for name, q in (
                ("forecast", p),
                ("count", reveal(p, target, [0, 1, 1] + [2] * 8)),
                ("first", reveal(p, target, [0, 1, 2] + [1] * 4 + [2] * 4)),
                ("sides", reveal(p, target, [0, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6])),
                ("roles", target),
            ):
                np.testing.assert_allclose(q[keep].sum(1), 1)
                prob = (prices * q).sum(1)
                vals[name] = np.c_[losses(b["win"], prob), ((prices * (q - target)).sum(1)) ** 2]
            for ref in ("forecast", "first", "sides"):
                score(rows, d, groups, split, "diagnostic", vals, ["winner", "log", "proxy"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseinletvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
