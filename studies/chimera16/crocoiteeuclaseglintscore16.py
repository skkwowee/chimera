"""Prospective event, reply, actor, time and winner scores matched to Foam."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, drift, load_data, losses, price, reduce, score, shift, truth, units
from crocoiteeuclasefoamtime16 import ember
from crocoiteeuclaseglintroll16 import MODES, ROLE, SPLITS, G, V, foam, load, store


def names():
    for name in MODES:
        for run in ("full", "flat", "unlink", "reverse") if name in ("clock", "sync") else ("full",):
            yield name + "_" + run


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    s, _ = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    t, u = f["times"].T
    bins = ((u - t - 1) // 32)[:, None] == np.arange(6)
    bins = bins & (u[:, None] < 193)
    reply = target[:, [3, 7]].sum(1)
    real = (f["follow"] * ROLE[f["labels"][:, 0], :, 0]) @ np.eye(10)[G]
    rows = []
    with (
        np.load(store("roll")) as net,
        np.load(foam("path")) as old,
        np.load(ember("roll")) as refnet,
        np.load(drift("ablate")) as anchor,
    ):
        for split in SPLITS:
            prices = price(b, split, keep, s, target)
            baseline = anchor["192_" + split + "_flags"]
            vals = {}
            ref = (prices * refnet[split + "_action_law"]).sum(1)
            gaps = {}
            actors = {}
            for name in ("joint", "flat", *names()):
                key = split + "_" + name
                bank = old if name in ("joint", "flat") else net
                p = bank[key + "_law"]
                q = bank[key + "_second"]
                h = bank[key + "_reply"] - real
                delta = q - f["follow"]
                actors[name] = np.c_[
                    delta.sum(1) ** 2 + (delta**2).sum(1),
                    delta.sum(1) ** 2 + ((delta @ np.eye(10)[V]) ** 2).sum(1),
                    (h**2).sum(1) + h.sum(1) ** 2,
                    (h**2).sum(1),
                ]
                if bank is net:
                    a = bank[key + "_gap"]
                    err = a.sum(2) - bins
                    e = a[:, :, 0] - bins * reply[:, None]
                    gaps[name] = np.c_[
                        (err**2).sum(1) + err.sum(1) ** 2, err[:, 0] ** 2, (e**2).sum(1) + e.sum(1) ** 2, e[:, 0] ** 2
                    ]
                priced = (prices * p).sum(1)
                w = shift(baseline, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1),
                    (reduce(p) - reduce(target)) ** 2,
                    (priced - b["win"]) ** 2,
                    losses(b["win"], w),
                ]
            for refname in ("joint", "flat", "clock_full", "sync_full", "constant_full"):
                if refname in gaps:
                    score(rows, d, groups, split, "timing", gaps, ["gap", "fast", "tradegap", "fasttrade"], refname)
                score(rows, d, groups, split, "events", actors, ["pair", "victim", "responder", "player"], refname)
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
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseglintscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
