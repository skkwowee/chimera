"""Learn objective and outcome costs of the next two casualties inside training folds."""

import numpy as np
from crocoiteeuclaseknellprice16 import A, B, design, drift, load_data
from crocoiteeuclasenorthnet16 import SPLITS, fit, panel, store
from crocoiteeuclasenorthreplace16 import merit
from scipy.special import expit


def inputs():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("replace")) as f:
        features = dict(f)
    with np.load(merit("factor")) as f:
        sets = f["sets"]
        np.testing.assert_array_equal(q, f["q"])
    with np.load(merit("price")) as f:
        actual = f["actual"]
    _, designs = load_data()
    with np.load(drift("clock")) as a:
        c = dict(a)
    x, p = next((x, p) for tag, x, p in design(b, z, *designs["flags"], c) if tag == "joint")
    loss = sets.reshape(-1, 2, 5).sum(2)
    index = ((loss[:, 0, None] == A) & (loss[:, 1, None] == B)).argmax(1)
    block = p[q][:, index, :-1]
    return b, q, keep, x[q], block, features, actual, plant


def main():
    b, q, keep, x, block, features, actual, plant = inputs()
    out = {}
    for tag in ("flat", "current", "site", "nav", "line", "other", "wrong", "shot", "reach", "shuffle"):
        base = x if tag == "flat" else np.c_[x, features["base"]]
        a = block
        if tag not in ("flat", "current"):
            parts = [block]
            if tag in ("other", "wrong", "shot", "reach"):
                parts.append(features["site"])
            a = np.concatenate([*parts, features[tag]], 2)
        train = np.c_[base, a[np.arange(len(q)), actual]]
        for split in SPLITS:
            tr = b[split + "_tr"][:, q] & keep
            te = b[split + "_te"][:, q].argmax(0)
            for kind, y in (("win", b["win"][q]), ("plant", plant <= 768)):
                w = fit(train, y, tr, 120)[te]
                offset = w[:, 0] + (w[:, 1 : 1 + base.shape[1]] * base).sum(1)
                out[split + "_" + tag + "_" + kind] = expit(
                    offset[:, None] + np.einsum("ijk,ik->ij", a, w[:, 1 + base.shape[1] :])
                )
        print(tag)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
