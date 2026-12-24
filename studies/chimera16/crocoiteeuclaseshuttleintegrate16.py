"""Counterfactual redistribution of a fixed model probability, never of actual kills."""

import numpy as np
from crocoiteeuclaseshuttlevalue16 import (
    data,
    expit,
    folds,
    heddle,
    helper,
    loss,
    options,
    read,
    resources,
    store,
    values,
    weave,
)
from crocoiteeuclaseweaveprice16 import code


def main():
    b, *_ = data()
    h = read("data", weave)
    g = read("grid", heddle)
    l = read("law", store)
    p = read("value", store)
    law = read("law", weave)
    ref = read("return", weave)
    x = resources(h, g)
    i, q, j = l["i"], l["q"], l["j"]
    n = int(h["size"])
    u, v = h["u"][: len(i)], h["v"][: len(i)]
    branch = values(g)["full"][:n]
    case = code(v >= 5, False, g["j"][i] == np.maximum(u, v), False)[:, None] + [4, 0]
    delta = loss(x, i, v)
    trade = delta + loss(x, i, u)
    extra = helper(g, x, i[q], v[q], j)
    assert not extra[l["size"][q] == 1].any()
    out = {}

    def total(w):
        return np.bincount(i, weights=w, minlength=n)

    def compact(w):
        return np.bincount(q, weights=w, minlength=len(i))

    for k, _, te in folds(b, h["src"]):
        mass = law[k + "rollingpairmass"]
        rest = 1 - total(mass.sum(1))
        rate = l[k + "nowrate"]
        shares = {tag: l[k + tag] for tag in ["now", "pair", "space", "wrong", "damage"]}
        shares["shuffle"] = shares["now"][l["rotate"]]
        for share in shares.values():
            np.testing.assert_allclose(compact(share), l["size"] > 0, atol=1e-9)
        for tag, (a, c) in options().items():
            w = p[k + tag][te[:n]]
            off = 1 + h["rich"].shape[1]
            baseline = w[:, 0] + (w[:, 1:off] * h["rich"][:n]).sum(1)
            d = off + branch.shape[2]
            slope = baseline[:, None] + np.einsum("ijk,ik->ij", branch, w[:, off:d])
            lost = w[:, d : d + len(a)]
            first = expit(slope[i[:, None], case] + (lost[i] * delta[:, a]).sum(1)[:, None])
            back = slope[i[:, None], case + 1] + (lost[i] * trade[:, a]).sum(1)[:, None]
            effect = (extra[:, c] * w[i[q], d + len(a) :]).sum(1)
            value = expit(back[q] + effect[:, None])
            fixed = rest * expit(baseline) + total((mass * (1 - rate) * first).sum(1))
            payoff = (value * (mass * rate)[q]).sum(1)
            for name, share in shares.items():
                pred = fixed + total(compact(payoff * share))
                out[k + tag + name] = pred
                if not c:
                    np.testing.assert_allclose(pred, out[k + tag + "now"], atol=1e-10)
            simple = l[k + "pairrate"]
            flat = np.column_stack([compact(value[:, j0] * shares["pair"]) for j0 in range(2)])
            out[k + tag + "simple"] = rest * expit(baseline) + total(
                (mass * ((1 - simple) * first + simple * flat)).sum(1)
            )
            if tag == "weave":
                np.testing.assert_allclose(out[k + "weavenow"], ref[k + "nowwin"], atol=1e-7)
                np.testing.assert_allclose(out[k + "weavesimple"], ref[k + "pairwin"], atol=1e-7)
            if tag == "full":
                spread = np.abs(value - value[np.argsort(l["rotate"])])
                out[k + "bound"] = total(compact((spread * (mass * rate)[q]).sum(1) * shares["now"]))
            print(k, tag, flush=True)
    np.savez(store("integrate"), **out)


if __name__ == "__main__":
    main()
