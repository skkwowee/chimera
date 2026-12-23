"""Reconcile the probability of two deaths with feasible first-victim sides."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, drift, load_data, losses, price, reduce, score, shift, truth, units
from crocoiteeuclasefoamtime16 import ember
from crocoiteeuclaseglintroll16 import SPLITS, foam, load, store


def replace(p, want):
    q = p[:, 3:].reshape(-1, 2, 4)
    mass = q.sum(2)
    cap = (mass + p[:, 1:3]) * (mass > 0)
    total = np.minimum(want, cap.sum(1))
    scale = total / mass.sum(1).clip(1e-15)
    used = np.minimum(cap, mass * scale[:, None])
    room = (total - used.sum(1)).clip(0)
    more = (cap - used).clip(0)
    used += room[:, None] * more / more.sum(1, keepdims=True).clip(1e-15)
    after = q * (used / mass.clip(1e-15))[:, :, None]
    v = np.c_[p[:, 0], p[:, 1:3] + mass - used, after.reshape(-1, 8)]
    assert v.min() > -1e-8
    np.testing.assert_allclose(v.sum(1), 1, atol=1e-9)
    np.testing.assert_allclose(v[:, 3:].sum(1), total, atol=1e-9)
    return v


def variants(a, raw, s):
    p = a[s + "joint_law"]
    base = p[:, 3:].sum(1)
    yield "joint", p
    yield "flat", a[s + "flat_law"]
    for name in ("direct", "nested", "product"):
        v = raw[s + name]
        yield name, replace(p, v)
        yield name + "Half", replace(p, 0.5 * (v + base))
    yield "hybrid", replace(p, (1 - p[:, 0]) * raw[s + "conditional"])


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    second = f["times"][:, 1] < 193
    s, _ = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with (
        np.load(store("count")) as raw,
        np.load(foam("path")) as a,
        np.load(ember("roll")) as refnet,
        np.load(drift("ablate")) as anchor,
    ):
        for split in SPLITS:
            prices = price(b, split, keep, s, target)
            baseline = anchor["192_" + split + "_flags"]
            vals = {}
            ref = (prices * refnet[split + "_action_law"]).sum(1)
            rawvals = {}
            key = split + "_"
            for name in ("base", "active", "direct", "product", "nested"):
                v = raw[key + name]
                rawvals[name] = np.c_[losses(second.astype(float), v), v]
            for name, p in variants(a, raw, key):
                priced = (prices * p).sum(1)
                w = shift(baseline, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1),
                    (reduce(p) - reduce(target)) ** 2,
                    (priced - b["win"]) ** 2,
                    losses(b["win"], w),
                ]
                v = p[:, 3:].sum(1)
                rawvals["aligned_" + name] = np.c_[losses(second.astype(float), v), v]
            for refname in ("aligned_joint", "direct", "nested"):
                score(rows, d, groups, split, "prob", rawvals, ["second", "nll", "mean"], refname)
            for refname in ("joint", "flat", "nested"):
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseglintmass.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
