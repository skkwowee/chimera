"""Prospective follow-up and round predictions integrated over shooter, target and time."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, drift, fit, load_data, losses, price, reduce, score, shift, truth, units
from crocoiteeuclasefoamroll16 import MODES, ROLE, SPLITS, G, V, ember, load, store, variants


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    f, designs = load_data()
    keep = f["keep"]
    target = truth(f)
    s, extra = designs["flags"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("roll")) as net, np.load(ember("roll")) as old, np.load(drift("ablate")) as anchor:
        for split in SPLITS:
            prices = price(b, split, keep, s, target)
            direct = fit(np.c_[s, extra], target, b[split + "_tr"] & keep, b[split + "_te"], s.shape[1]).clip(0, 1)
            direct /= direct.sum(1, keepdims=True)
            baseline = anchor["192_" + split + "_flags"]
            vals = {}
            ref = (prices * old[split + "_action_law"]).sum(1)
            replies = {}
            actors = {}
            real = (f["follow"] * ROLE[f["labels"][:, 0], :, 0]) @ np.eye(10)[G]
            np.testing.assert_allclose(real.sum(1), target[:, [3, 7]].sum(1))
            for name in ["direct", "ember"] + [tag for mode in MODES for tag, _ in variants(mode)]:
                key = split + "_" + name
                if name == "direct":
                    p = direct
                else:
                    if name == "ember":
                        p = old[split + "_response_law"]
                        q = old[split + "_response_second"]
                    else:
                        p = net[key + "_law"]
                        q = net[key + "_second"]
                        h = net[key + "_reply"] - real
                        actors[name] = np.c_[(h**2).sum(1) + h.sum(1) ** 2, (h**2).sum(1)]
                    delta = q - f["follow"]
                    replies[name] = np.c_[
                        delta.sum(1) ** 2 + (delta**2).sum(1), delta.sum(1) ** 2 + ((delta @ np.eye(10)[V]) ** 2).sum(1)
                    ]
                priced = (prices * p).sum(1)
                w = shift(baseline, priced, ref, 1)
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1),
                    (reduce(p) - reduce(target)) ** 2,
                    (priced - b["win"]) ** 2,
                    losses(b["win"], w),
                ]
            for refname in ("ember", "clock", "helper", "sight"):
                if refname != "ember":
                    score(rows, d, groups, split, "ally", actors, ["responder", "player"], refname)
                score(rows, d, groups, split, "events", replies, ["pair", "victim"], refname)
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
