"""Compare exact second-event and priced winner forecasts with fixed first-event probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import OUT, losses, reduce, score, units
from crocoiteeuclasearcside16 import amount
from crocoiteeuclasebowprice16 import SPLITS, B, I, J, load, observed, path, shift, store, table, truth
from crocoiteeuclasebowrelay16 import G, V, order
from crocoiteeuclasecordsource16 import SHARE
from crocoiteeuclasecordsource16 import store as cord


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    y = observed(b)
    target = B[y]
    groups = units(dict(r=ids), r, dict(all=keep))
    victim, gun, _, two, _ = order(b)
    pair = two[:, None] & (victim[:, 1, None] == V) & (gun[:, 1, None] == G)
    eye = np.eye(11)
    rows = []
    with (
        np.load(store("law")) as bank,
        np.load(store("pool")) as pooled,
        np.load(cord("pool")) as flags,
        np.load(cord("follow")) as new,
        np.load(store("price")) as anchor,
    ):
        for split in SPLITS:
            key = split + "_"
            price = table(b, split, label, keep)
            vals = {}
            ref = None
            for name in ("cue", "motion", "stale", "partial", "move", "late", "shots", *SHARE):
                src = (
                    bank
                    if name in ("cue", "motion", "stale")
                    else flags
                    if name == "shots"
                    else new
                    if name in SHARE
                    else pooled
                )
                joint = src[key + name]
                law = joint @ B
                diff = src[key + name + "_second"] - pair
                second = joint @ eye[J] - eye[J[y]]
                initial = joint @ eye[I]
                if name == "cue":
                    ref = initial
                np.testing.assert_allclose(initial, ref, atol=1e-10)
                updated = shift(anchor[key + "base"], (price * law).sum(1), anchor[key + "raw"], 1)
                vals[name] = np.c_[
                    ((law - target) ** 2).sum(1),
                    (reduce(law) - reduce(target)) ** 2,
                    (diff**2).sum(1) + diff.sum(1) ** 2,
                    (second**2).sum(1),
                    (amount(law)[:, 1] - amount(target)[:, 1]) ** 2,
                    losses(b["win"], updated),
                ]
            for baseline in ("partial", "shots", "turn"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "duels",
                    vals,
                    ["law", "second", "reply", "streak", "back", "pair", "victim", "signed", "win", "log"],
                    baseline,
                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordcontrol.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
