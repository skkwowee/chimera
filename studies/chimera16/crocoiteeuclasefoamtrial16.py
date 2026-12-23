"""Score full pre-event distributions, including reads without a subsequent duel."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, drift, fit, load_data, losses, price, reduce, score, shift, truth, units
from crocoiteeuclasefoampath16 import SPLITS, V, ember, load, store

TAGS = ("joint", "hazard", "half", "flat", "frozen", "shared", "fixed")


def cost(p, y):
    d = p - y
    return (d**2).sum(1) + d.sum(1) ** 2


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    t = f["times"][:, 0]
    bins = (t[:, None] - 1) // 32 == np.arange(6)
    early = f["y"] & (t[:, None] <= 32)
    s, extra = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with (
        np.load(store("path")) as net,
        np.load(ember("roll")) as old,
        np.load(drift("ablate")) as anchor,
        np.load(store("roll")) as solo,
        np.load(store("time")) as timing,
    ):
        for split in SPLITS:
            prices = price(b, split, keep, s, target)
            direct = fit(
                np.c_[s, extra], np.c_[bins, ~bins.any(1)], b[split + "_tr"] & keep, b[split + "_te"], s.shape[1]
            ).clip(0, 1)
            direct /= direct.sum(1, keepdims=True)
            baseline = anchor["192_" + split + "_flags"]
            vals = {}
            ref = (prices * old[split + "_action_law"]).sum(1)

            def timingcost(p):
                e = (p - bins).cumsum(1)
                return np.c_[cost(p, bins), (e**2).sum(1), e[:, 0] ** 2, e[:, 2] ** 2, e[:, -1] ** 2]

            times = {"direct": timingcost(direct[:, :-1])}
            events = {}
            for name in ("ember", "clock", "sync", *TAGS):
                key = split + "_" + name
                if name in ("ember", "clock", "sync"):
                    source = old if name == "ember" else solo
                    oldkey = split + "_response" if name == "ember" else key
                    p = source[oldkey + "_law"]
                    q = source[oldkey + "_second"]
                    a = old[split + "_response_first"]
                    joint = a[:, :, None] * timing[split + "_response"]
                    u = joint[:, :, 0]
                    h = joint.sum(1)
                else:
                    p = net[key + "_law"]
                    q = net[key + "_second"]
                    a = net[key + "_first"]
                    u = net[key + "_early"]
                    h = net[key + "_bins"]
                times[name] = timingcost(h)
                events[name] = np.c_[
                    cost(u, early),
                    cost(a, f["y"]),
                    cost(q, f["follow"]),
                    cost(q @ np.eye(10)[V], f["follow"] @ np.eye(10)[V]),
                ]
                priced = (prices * p).sum(1)
                w = shift(baseline, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1),
                    (reduce(p) - reduce(target)) ** 2,
                    (priced - b["win"]) ** 2,
                    losses(b["win"], w),
                ]
            for refname in ("ember", "joint", "shared", "hazard"):
                score(rows, d, groups, split, "time", times, ["bin", "rank", "early", "short", "any"], refname)
                score(rows, d, groups, split, "events", events, ["rapid", "first", "pair", "victim"], refname)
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamtrial.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
