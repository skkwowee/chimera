"""Marginalize the first pair and timing before calling a specific returning teammate."""

import numpy as np
from crocoiteeuclaseweavelaw16 import combine, heddle
from crocoiteeuclaseweavethird16 import TAGS, data, design, features, folds, index, past, read, store


def main():
    b, *_ = data()
    h = read("data", store)
    g = read("grid", heddle)
    z = read("features", store)
    w = read("third", store)
    law = read("law", store)
    n = int(h["size"])
    m = np.searchsorted(h["i"], n)
    i = h["i"][:m]
    damage = past(h)
    lookup = index(h)
    out = {}
    sel = np.flatnonzero(z["allow"][:m])
    splits = list(folds(b, h["src"]))
    price = read("price", store)
    for start in range(0, len(sel), 24000):
        ids = sel[start : start + 24000]
        row = i[ids]
        parts = design(h, z, lookup, damage, ids)
        mask = parts[0]
        side = h["v"][ids] // 5
        col = side[:, None] * 5 + np.arange(5)
        for tag in TAGS:
            x = features(parts, tag)
            for k, _, te in splits:
                key = k + tag
                if key + "all" not in out:
                    out[key + "all"] = np.zeros((n, 10))
                    out[key + "given"] = np.zeros((n, 5))
                    out[key + "sum"] = np.zeros((m, 2))
                coef = w[key][te[row]]
                logits = np.einsum("ijk,ik->ij", x, coef[:, :-1])
                score = np.exp(logits[:, :, None] + coef[:, -1, None, None] * np.array([1, 0])) * mask[:, :, None]
                prob = score / (1 + score.sum(1, keepdims=True))
                out[key + "sum"][ids] = prob.sum(1)
                event = z["yes"][ids]
                out[key + "given"][row[event]] = prob[event, :, (h["dt"][row[event]] > 64).astype(int)]
                mass = law[k + "rollingpairmass"][ids]
                ret = (prob * mass[:, None]).sum(2)
                np.add.at(out[key + "all"], (row[:, None], col), ret)
        print(start, flush=True)
    for k, _, _ in splits:
        for tag in TAGS:
            key = k + tag
            total = out.pop(key + "sum")
            tree = combine(h, g, law[k + "rollingpairmass"], total)
            np.testing.assert_allclose(tree[:, 2::2].sum(1), out[key + "all"].sum(1), atol=1e-10)
            out[key + "win"] = (tree * price[k + "fullrolling"]).sum(1)
    np.savez(store("return"), **out)


if __name__ == "__main__":
    main()
