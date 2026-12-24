"""Split each rolling trade probability over currently live teammates, before the duel."""

import numpy as np
from crocoiteeuclasevanesector16 import OUT
from crocoiteeuclaseweavelaw16 import combine, heddle
from crocoiteeuclaseweavethird16 import data, design, features, folds, index, past, read
from crocoiteeuclaseweavethird16 import store as weave


def store(k):
    return OUT / ("crocoiteeuclaseshuttle" + k + "-local.npz")


def main():
    b, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    z = read("features", weave)
    w = read("third", weave)
    law = read("law", weave)
    ref = read("return", weave)
    price = read("price", weave)
    n = int(h["size"])
    m = np.searchsorted(h["i"], n)
    i = h["i"][:m]
    damage = past(h)
    lookup = index(h)
    splits = list(folds(b, h["src"]))
    ids = np.arange(m)
    parts = design(h, z, lookup, damage, ids)
    mask = parts[0]
    q, p = np.where(mask)
    j = h["v"][q] // 5 * 5 + p
    size = mask.sum(1)
    assert (j != h["v"][q]).all()
    assert g["live"][i[q], j].all()
    start = np.cumsum(size) - size
    rotate = start[q] + (np.arange(len(q)) - start[q] + 1) % size[q]
    assert (q[rotate] == q).all()
    out = dict(i=i, q=q, j=j, size=size, rotate=rotate)
    for tag in ["now", "pair", "space", "damage", "wrong"]:
        x = features(parts, tag)
        for k, _, te in splits:
            key = k + tag
            coef = w[key][te[i]]
            logits = np.einsum("ijk,ik->ij", x, coef[:, :-1])
            score = np.exp(logits) * mask
            total = score.sum(1)
            share = score[q, p] / total[q]
            odds = total[:, None] * np.exp(coef[:, -1, None] * [1, 0])
            ret = odds / (1 + odds)
            tree = combine(h, g, law[k + "rollingpairmass"], ret)
            np.testing.assert_allclose((tree * price[k + "fullrolling"]).sum(1), ref[key + "win"], atol=1e-10)
            mass = (law[k + "rollingpairmass"] * ret).sum(1)
            byslot = np.bincount(i[q] * 10 + j, weights=mass[q] * share, minlength=n * 10).reshape(n, 10)
            np.testing.assert_allclose(byslot, ref[key + "all"], atol=1e-10)
            if tag in ["pair", "now"]:
                out[key + "rate"] = ret
            out[key] = share
        print(tag, flush=True)
    print(n, m, len(q), np.bincount(size))
    np.savez(store("law"), **out)


if __name__ == "__main__":
    main()
