"""Round-weighted transfer, with separate training and evaluation clocks."""

import numpy as np
from crocoiteeuclasechallislabel16 import read, store, weave
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasesergefit16 import data, expit, folds, panel, probs
from crocoiteeuclasesergefit16 import store as serge


def load():
    o, g, z, c, ix, d, x = panel()
    r = o["r"][ix]
    y = o["win"][ix]
    h = g["h"]
    i = ix[h]
    v = g["b"]
    a = read("data", weave)
    fg = read("grid", serge)
    victim = read("label", store)["victim"]

    def design(p):
        row = np.arange(len(p))
        side = np.where(p < 5, 1, -1)
        return (
            np.c_[side, fg["scarce"][row, p], fg["access"][row, p, ::-1], fg["resources"][row, p]] * (p >= 0)[:, None]
        )

    sign = np.where(v < 5, 1, -1)
    count = o["live"][i].reshape(-1, 2, 5).sum(2)[np.arange(len(v)), v // 5]
    hp = o["x"][i, -1, v, 0] / 100
    resources = sign[:, None] * np.c_[hp, o["kit"][i, v], o["gear"][i, v]]
    test = np.c_[sign, sign / count, d["current"][h, v, :2], resources]
    return a, o, g, z, c, ix, r, y, h, x, test, design(victim), design(a["victim"])


def masks(b, a, o, ix):
    r = o["r"][ix]
    for (k, tr, _te), (kk, orig, held) in zip(folds(b, a["src"]), folds(b, o["src"][ix]), strict=True):
        assert k == kk
        for j, mask in enumerate(tr):
            assert not np.intersect1d(a["r"][mask], r[held == j]).size
            assert set(r[orig[j]]) == set(a["r"][mask]) & set(r)
        yield k, tr, held


def train(x, y, r, tr, held, pen=1):
    w = tr / np.bincount(r)[r]
    w *= 500 / w.sum(1, keepdims=True)
    return fit(x, y, w, pen)[held]


def score(coef, x, test, h, q):
    off = x.shape[1] + 1
    base = coef[:, 0] + (coef[:, 1:off] * x).sum(1)
    p = expit(base)
    if coef.shape[1] == off:
        return p
    change = expit(base[h] + (coef[h, off:] * test).sum(1)) - p[h]
    return p + np.bincount(h, q * change)


def main():
    b, *_ = data()
    a, o, g, z, c, ix, r, y, h, x, test, matched, old = load()
    ref = read("carry", serge)
    out = dict(y=y)
    for k, tr, held in masks(b, a, o, ix):
        q = probs(k, c, z)["split"]
        for tag, design in [
            ("direct", a["rich"]),
            ("old", np.c_[a["rich"], old]),
            ("matched", np.c_[a["rich"], matched]),
        ]:
            coef = train(design, a["win"], a["r"], tr, held)
            out[k + tag] = score(coef, x, test, h, q)
        for tag, key in [("direct", "direct1"), ("old", "joint1split")]:
            np.testing.assert_allclose(out[k + tag], ref[k + key], atol=1e-8)
        for tag in ["old", "matched"]:
            out[k + tag + "half"] = 0.5 * (out[k + "direct"] + out[k + tag])
        print(k, flush=True)
    np.savez(store("base"), **out)


if __name__ == "__main__":
    main()
