"""Transfer signed loss values from scheduled reads to the death tick under identical folds."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasesergefit16 import data, expit, folds, panel, probs, read, store
from crocoiteeuclasesergegrid16 import weave


def main():
    b, *_ = data()
    o, g, z, c, ix, d, x = panel()
    r = o["r"][ix]
    y = o["win"][ix]
    h = g["h"]
    i = ix[h]
    v = g["b"]
    a = read("data", weave)
    fg = read("grid", store)
    take = a["yes"]
    row = np.arange(len(take))
    side = np.where(a["victim"] < 5, 1, -1)
    victim = a["victim"]
    sign = np.where(v < 5, 1, -1)
    count = o["live"][i].reshape(-1, 2, 5).sum(2)[np.arange(len(v)), v // 5]
    hp = o["x"][i, -1, v, 0] / 100
    resources = sign[:, None] * np.c_[hp, o["kit"][i, v], o["gear"][i, v]]
    train = (
        np.c_[side, fg["scarce"][row, victim], fg["access"][row, victim, ::-1], fg["resources"][row, victim]]
        * take[:, None]
    )
    test = np.c_[sign, sign / count, d["current"][h, v, :2], resources]
    assert x.shape[1] == a["rich"].shape[1]
    ref = read("isolate", store)
    out = dict(y=y)
    for (k, tr, _te), (kk, _orig, held) in zip(folds(b, a["src"]), folds(b, o["src"][ix]), strict=True):
        assert k == kk
        for j, mask in enumerate(tr):
            assert not np.intersect1d(a["r"][mask], r[held == j]).size
        for pen in [1, 3, 10]:
            w = tr / np.bincount(a["r"])[a["r"]]
            w *= 500 / w.sum(1, keepdims=True)
            for tag, n in [("direct", 0), ("side", 2), ("access", 4), ("joint", 7)]:
                coef = fit(np.c_[a["rich"], train[:, :n]], a["win"], w, pen)[held]
                off = x.shape[1] + 1
                base = coef[:, 0] + (coef[:, 1:off] * x).sum(1)
                p = expit(base)
                if not n:
                    out[k + tag + str(pen)] = p
                    continue
                change = expit(base[h] + (coef[h, off:] * test[:, :n]).sum(1)) - p[h]
                for name, q in probs(k, c, z).items():
                    out[k + tag + str(pen) + name] = p + np.bincount(h, q * change)
        for tag in ["direct", "jointsplit", "accesssplit"]:
            out[k + "local" + tag] = ref[k + tag]
        print(k, flush=True)
    np.savez(store("carry"), **out)


if __name__ == "__main__":
    main()
