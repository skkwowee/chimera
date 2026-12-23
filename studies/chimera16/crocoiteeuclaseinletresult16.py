"""Test prospective second-duel allocations with matched exposure and first-event controls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, drift, load_data, losses, price, reduce, score, shift, truth, units
from crocoiteeuclasefoamtime16 import ember
from crocoiteeuclaseinletchoice16 import SPLITS, R, T, V, load, store
from crocoiteeuclaseinletorient16 import TAGS as HELP

TAGS = ("glint", "hinge", "pooled", *HELP, *(name + "Mix" for name in HELP))


def cost(delta):
    return (delta**2).sum(1) + delta.sum(1) ** 2


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    s, _ = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with (
        np.load(store("roll")) as old,
        np.load(store("swing")) as net,
        np.load(ember("roll")) as refnet,
        np.load(drift("ablate")) as anchor,
        np.load(drift("slot")) as bank,
        np.load(ember("volume")) as vol,
    ):
        i, j = bank["192_row"], bank["192_slot"]
        y = bank["192_y"][:, 2]
        personal = units(dict(r=ids), r[i], dict(live=keep[i]))
        for split in SPLITS:
            prices = price(b, split, keep, s, target)
            baseline = anchor["192_" + split + "_flags"]
            vals = {}
            actors = {}
            survivor = {}
            ref = (prices * refnet[split + "_action_law"]).sum(1)
            base = vol["192_" + split + "_total"][:, 2]
            survivor["ember"] = (base - y)[:, None] ** 2
            for name in TAGS:
                k = split + "_" + ("turn" if name == "pooled" else name) + "_"
                source = old if name in ("glint", "hinge", "pooled") else net
                a = old[k + "first"] if source is old else old[split + "_turn_first"]
                q = source[k + "second"]
                p = source[k + "law"]
                delta = q - f["follow"]
                actors[name] = np.c_[
                    ((delta[:, T] + delta[:, R]) ** 2).sum(1) + delta.sum(1) ** 2,
                    cost(a - f["y"]),
                    cost(delta),
                    cost(delta @ np.eye(10)[V]),
                ]
                risk = ((a + q) @ np.eye(10)[V])[i, j]
                survivor[name] = (risk - y)[:, None] ** 2
                survivor[name + "Blend"] = (0.5 * (base + risk) - y)[:, None] ** 2
                priced = (prices * p).sum(1)
                w = shift(baseline, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1),
                    (reduce(p) - reduce(target)) ** 2,
                    (priced - b["win"]) ** 2,
                    losses(b["win"], w),
                ]
            for refname in ("pooled", "utility"):
                score(rows, d, groups, split, "events", actors, ["unordered", "first", "pair", "victim"], refname)
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "sequence",
                    vals,
                    ["law", "second", "reply", "repeat", "return", "raw", "win", "log"],
                    refname,
                )
            for refname in ("pooled", "utility"):
                score(rows, d, personal, split, "survival", survivor, ["death"], refname)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseinletresult.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
