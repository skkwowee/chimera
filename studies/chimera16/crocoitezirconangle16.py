"""Test whether candidate-relative geometry adds to a shared second-edge score."""

import numpy as np
import pandas as pd
from crocoitezirconscore16 import (
    FIELD,
    NET,
    OUT,
    PEEK,
    TABLE,
    decode,
    development,
    forecast,
    price,
    project,
    relations,
    sample,
    score,
    truth,
    units,
)
from crocoitezirconturn16 import FILE, geometry
from scipy.special import softmax


def predict(z, f, split, i, e, group, mode):
    key = split + "_"
    raw = f[key + mode].astype(float)
    fold = f[key + "fold"][i]
    coef = f[key + mode + "_coef"]
    logits = raw[i[:, None], np.arange(50), group]
    for start in range(0, len(e), 8192):
        ix = slice(start, start + 8192)
        feat = geometry(z, f["s"], i[ix], e[ix], mode)
        offset = feat @ coef[fold[ix]]
        logits[ix] += np.take_along_axis(offset, group[ix, :, None], axis=2)[:, :, 0]
    logits[~(relations()[0][e] & f["valid"][i])] = -1000
    return softmax(np.c_[logits, raw[i, e, 4]], axis=1)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(TABLE) as bank,
    ):
        s = f["s"]
        ix = np.searchsorted(bank["s"], s)
        np.testing.assert_array_equal(s, bank["s"][ix])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        first = f["firstedge"]
        actual = f["nextedge"]
        ordered = actual < 50
        plans = units(dict(r=ids), r, dict(all=s >= 0, ordered=ordered, clear=z["view"][s, 7].any((1, 2))))
        y = truth(f)
        idx = np.arange(len(s))
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, _ = forecast(z, f, field, net, peek, split)
            pos = np.zeros(len(s), int)
            ok = first[i] == e
            pos[i[ok]] = np.where(ok)[0]
            costs = {}
            diag = {}
            for mode in ("mute", "current", "ahead", "back", "wrong"):
                if split != "strict" and mode in ("back", "wrong"):
                    continue
                q = predict(z, f, split, i, e, group, mode)
                edge, second, raw = decode(v, i, e, mass, group, q)
                hit = second[idx, actual]
                path = project(raw, f["feed"])["path"]
                win = price(bank[split][ix], path, bank["illegal"][ix])
                costs[mode] = np.c_[
                    1 - 2 * hit + (second**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    (second[:, 50] - ~ordered) ** 2,
                    ((path - y["path"]) ** 2).sum(1),
                    (win - bank["y"][ix]) ** 2,
                ]
                cond = q[pos]
                rank = cond[:, :50] / cond[:, :50].sum(1, keepdims=True).clip(1e-50)
                diag[mode] = np.c_[1 - 2 * rank[idx, actual.clip(max=49)] + (rank**2).sum(1), rank.argmax(1) != actual]
            for ref in ("current", "ahead"):
                score(
                    rows,
                    d,
                    {k: plans[k] for k in ("all", "clear")},
                    split,
                    "board",
                    costs,
                    ["second", "log", "occurs", "path", "win"],
                    ref,
                )
                score(rows, d, {"ordered": plans["ordered"]}, split, "giventwo", diag, ["rank", "error"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitezirconangle.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
