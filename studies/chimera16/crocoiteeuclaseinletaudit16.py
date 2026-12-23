"""Diagnose conditional second-duel allocation. Marginal swaps are scoring controls only."""

import numpy as np
import pandas as pd
from crocoiteeuclasehingescore16 import ember, pack, score, units, unpack
from crocoiteeuclaseinletchoice16 import OUT, SPLITS, R, T, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ember("pair")) as f:
        keep = f["keep"]
        y = f["follow"].astype(float)
    with np.load(store("field")) as f:
        age = f["age"]
    hit = y.any(1)
    groups = units(dict(r=ids), r, dict(all=keep, fresh=keep & (age <= 32), old=keep & (age > 32)))
    given = units(dict(r=ids), r, dict(second=keep & hit))
    rows = []
    with np.load(store("roll")) as bank:
        for split in SPLITS:
            src = {k: bank[split + "_" + k + "_second"] for k in ("glint", "hinge", "turn", "wrong", "range", "old")}
            for name, left, right in (("first", "glint", "hinge"), ("new", "hinge", "turn")):
                a, p = unpack(src[left])
                bmass, q = unpack(src[right])
                src[name + "Allocation"] = pack(bmass, p)
                src[name + "Direction"] = pack(a, q)
            vals = {}
            cond = {}
            for name, v in src.items():
                delta = v - y
                vals[name] = np.c_[
                    (delta**2).sum(1) + delta.sum(1) ** 2, ((delta[:, T] + delta[:, R]) ** 2).sum(1) + delta.sum(1) ** 2
                ]
                norm = v / v.sum(1, keepdims=True).clip(1e-18)
                np.testing.assert_allclose(norm[hit & keep].sum(1), 1)
                delta = norm - y
                cond[name] = np.c_[
                    (delta**2).sum(1), ((delta[:, T] + delta[:, R]) ** 2).sum(1), delta[:, T].sum(1) ** 2
                ]
            for ref in ("glint", "hinge", "turn"):
                score(rows, d, groups, split, "live", vals, ["pair", "unordered"], ref)
                score(rows, d, given, split, "given", cond, ["pair", "unordered", "side"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseinletaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
