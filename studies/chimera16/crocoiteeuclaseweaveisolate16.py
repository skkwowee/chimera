"""Disentangle helper damage from damage in the original duel, conditional diagnostic only."""

import numpy as np
import pandas as pd
import torch
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclaseweavethird16 import design, features, gpu, index, past, solve


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    h = read("data", store)
    z = read("features", store)
    sel = np.flatnonzero(z["yes"] & z["allow"])
    i = h["i"][sel]
    parts = design(h, z, index(h), past(h), sel)
    mask = parts[0]
    who = h["responder"][i]
    y = (who[:, None] >= 0) & (who[:, None] % 5 == np.arange(5))
    mask0 = np.c_[mask, np.ones(len(mask), bool)]
    y0 = np.c_[y, ~y.any(1)]
    raw = parts[1]["damage"]
    base = features(parts, "now")
    early = np.broadcast_to((h["dt"][i] <= 64)[:, None], mask.shape)
    test = i < len(src)
    for k, tr, te in folds(b, h["src"]):
        err = {}
        weights = tr[:, i] / np.bincount(h["r"])[h["r"][i]]
        weights *= 1000 / weights.sum(1, keepdims=True)
        for tag, ix in [
            ("now", []),
            ("giving", [0]),
            ("taking", [1]),
            ("duel", [2]),
            ("helper", [0, 1]),
            ("damage", [0, 1, 2]),
        ]:
            a = torch.nn.functional.pad(gpu(np.dstack([base, raw[:, :, ix], early])), (0, 0, 0, 1))
            w = np.vstack(
                [
                    solve(a, gpu(mask0).bool(), gpu(y0), part)
                    for part in np.array_split(weights, (len(weights) + 15) // 16)
                ]
            )
            p = np.exp(np.einsum("ijk,ik->ij", a.cpu().numpy()[test], w[te[i[test]]])) * mask0[test]
            p /= p.sum(1, keepdims=True)
            err[tag] = np.c_[((p - y0[test]) ** 2).sum(1), (p[:, -1] - y0[test, -1]) ** 2]
        tests = [(tag, "now") for tag in err if tag != "now"] + [("damage", "duel"), ("damage", "helper")]
        compare(rows, d, h["r"][i[test]], test[test], 0, "given", k[:-1], err, tests, ["identity", "reply"])
    out = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "crocoiteeuclaseweavewho.csv")
    np.testing.assert_allclose(
        out.loc[out.design == "damage_vs_now", "difference"],
        -ref.loc[(ref.scope == "given") & (ref.design == "now_vs_damage"), "difference"]
        .to_numpy()
        .reshape(-1, 2)[:, ::-1]
        .ravel(),
        atol=1e-8,
    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseweaveisolate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
