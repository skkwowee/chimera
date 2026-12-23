"""Compare first and second directed duels with pooled direct regressions on the same reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcbranch16 import V
from crocoiteeuclasearcroll16 import losses, reduce, score, shift, units
from crocoiteeuclasecordinterval16 import fit
from crocoiteeuclasedriftlive16 import models
from crocoiteeuclaseemberhazard16 import OUT, drift
from crocoiteeuclaseemberrace16 import MODES, ROLE, SPLITS, load, store
from crocoiteeuclaseopalinerace16 import m


def truth(f):
    a, b = f["labels"].T
    first, second = f["times"].T < 193
    side = V[a] // 5
    return np.eye(11)[np.where(second, 3 + 4 * side + ROLE[a, b].argmax(1), np.where(first, 1 + side, 0))]


def price(b, split, keep, s, target):
    out = np.zeros_like(target)
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        x, st = m.transform(s, tr & keep)
        w = m.logistic(np.c_[x, 4 * target[tr & keep, 1:]], b["win"][tr & keep], penalty=120)
        out[te] = m.expit((st(s[te]) @ w[:-10])[:, None] + 4 * np.r_[0, w[-10:]])
    return out


def load_data():
    with np.load(drift("data")) as f:
        d = dict(f)
    with np.load(drift("clock")) as f:
        c = dict(f)
    with np.load(drift("stream")) as f:
        v = dict(f)
    with np.load(store("pair")) as f:
        pair = dict(f)
    designs = {name: (s, extra) for name, s, extra in models(d, c, v, 192)}
    return pair, designs


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("roll")) as net, np.load(drift("ablate")) as anchor:
        for split in SPLITS:
            s, extra = designs["flags"]
            prices = price(b, split, keep, s, target)
            direct = fit(np.c_[s, extra], target, b[split + "_tr"] & keep, b[split + "_te"], s.shape[1]).clip(0, 1)
            direct /= direct.sum(1, keepdims=True)
            baseline = anchor["192_" + split + "_flags"]
            vals = {}
            first = {}
            ref = (prices * net[split + "_action_law"]).sum(1)
            for name in (*MODES, "direct"):
                key = split + "_" + name
                if name == "direct":
                    p = direct
                else:
                    p = net[key + "_law"]
                    costs = []
                    for suffix, actual in (("_first", f["y"]), ("_second", f["follow"])):
                        delta = net[key + suffix] - actual
                        costs.extend(
                            [
                                delta.sum(1) ** 2 + (delta**2).sum(1),
                                delta.sum(1) ** 2 + ((delta @ np.eye(10)[V]) ** 2).sum(1),
                            ]
                        )
                    first[name] = np.column_stack(costs)
                priced = (prices * p).sum(1)
                w = shift(baseline, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1),
                    (reduce(p) - reduce(target)) ** 2,
                    (priced - b["win"]) ** 2,
                    losses(b["win"], w),
                ]
            for refname in ("action", "edge", "response"):
                score(
                    rows, d, groups, split, "events", first, ["pair", "victim", "secondPair", "secondVictim"], refname
                )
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseembersequence.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
