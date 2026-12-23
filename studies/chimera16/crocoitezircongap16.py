"""Evaluate the forecast mixture over all first-event times. Score
rapid exact returns separately from all second gun events."""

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
from crocoitezirconscore16 import FILE as BASE
from crocoitezircontime16 import FILE
from scipy.special import softmax


def timed(f, split, i, e, group, mode):
    key = split + "_"
    raw = f[key + mode].astype(float)
    fold = f[key + "fold"][i]
    coef = f[key + mode + "_delta"]
    weights = softmax(raw[i, e, 10:], axis=1)
    valid = relations()[0][e] & f["valid"][i]
    result = np.zeros((len(i), 101))
    for start in range(0, len(e), 4096):
        r = slice(start, start + 4096)
        a = i[r]
        kind = group[r]
        score = raw[a[:, None], np.arange(50), kind]
        late = raw[a[:, None], np.arange(50), kind + 4]
        values = np.c_[score, late]
        values[~np.tile(valid[r], (1, 2))] = -1000
        tags = np.c_[kind, kind + 4]
        for k in range(4):
            delta = np.take_along_axis(coef[fold[r], k], tags, axis=1)
            result[r] += weights[r, k, None] * softmax(np.c_[values + delta, raw[a, e[r], 8]], axis=1)
    np.testing.assert_allclose(result.sum(1), 1, atol=1e-7)
    return result


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as f,
        np.load(BASE) as base,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(TABLE) as bank,
    ):
        s = f["s"]
        ix = np.searchsorted(bank["s"], s)
        np.testing.assert_array_equal(s, bank["s"][ix])
        np.testing.assert_array_equal(s, base["s"])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        actual = f["nextedge"]
        plans = units(dict(r=ids), r, dict(all=s >= 0, clear=z["view"][s, 7].any((1, 2))))
        y = truth(f)
        idx = np.arange(len(s))
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, make = forecast(z, base, field, net, peek, split)
            costs = {}
            rapid = {}
            for mode in ("transfer", "pooled", "untimed", "static", "silent", "full"):
                if split != "strict" and mode == "silent":
                    continue
                if mode in ("transfer", "pooled"):
                    q = make("transfer" if mode == "transfer" else "full")
                    if mode == "transfer":
                        chance = project(v, f["feed"])["trade"]
                else:
                    both = timed(f, split, i, e, group, mode)
                    q = np.c_[both[:, :50] + both[:, 50:100], both[:, 100]]
                    chance = np.bincount(i, weights=mass * (both[:, :50] * (group == 0)).sum(1), minlength=len(s))
                edge, second, raw = decode(v, i, e, mass, group, q)
                hit = second[idx, actual]
                path = project(raw, f["feed"])["path"]
                win = price(bank[split][ix], path, bank["illegal"][ix])
                ret = np.bincount(i, weights=(edge * (group == 0)).sum(1), minlength=len(s))
                costs[mode] = np.c_[
                    1 - 2 * hit + (second**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    (ret - f["exact"]) ** 2,
                    ((path - y["path"]) ** 2).sum(1),
                    (win - bank["y"][ix]) ** 2,
                ]
                if mode != "pooled":
                    assert np.all(chance <= ret + 1e-6)
                    rapid[mode] = np.c_[(chance - y["trade"]) ** 2, (ret - chance - (f["branch"] == 2)) ** 2]
            score(rows, d, plans, split, "board", costs, ["second", "log", "return", "path", "win"], "full")
            score(rows, d, plans, split, "timing", rapid, ["rapid", "late"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitezircongap.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
