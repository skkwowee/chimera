"""Hold side and null mass fixed. Rotate access independently of victim equipment."""

import numpy as np
from crocoiteeuclasesergefit16 import branch, data, expit, folds, group, panel, probs, read, store


def offers(o, g, d):
    h = g["h"]
    v = g["b"]
    i = g["ix"][h]
    side = np.where(v < 5, 1, -1)
    count = o["live"][i].reshape(-1, 2, 5).sum(2)[np.arange(len(i)), v // 5]
    basic = np.c_[side, side / count]
    equip = side[:, None] * np.c_[o["x"][i, -1, v, 0] / 100, o["gear"][i, v], o["kit"][i, v]]
    route = d["current"][h, v, :2]
    other = d["current"][h, d["alt"][h, v], :2]
    yield "equip", np.c_[basic, equip]
    yield "access", np.c_[basic, route]
    yield "joint", np.c_[basic, equip, route]
    yield "wrong", np.c_[basic, equip, other]
    yield "lead", np.c_[basic, equip, route[:, 0]]
    yield "second", np.c_[basic, equip, route[:, 1]]
    yield "plain", np.c_[basic, equip, side * np.exp(-o["path"][i, -1, v] / 500)]


def uniform(g, q):
    h = g["h"]
    mass = group(g, q[:, None])[:, :, 0]
    count = group(g, np.ones_like(q[:, None]))[:, :, 0]
    w = (mass / count)[h, g["a"] // 5]
    np.testing.assert_allclose(group(g, w[:, None]), mass[:, :, None])
    return w


def main():
    b, *_ = data()
    o, g, z, c, ix, d, x = panel()
    y = o["win"][ix]
    r = o["r"][ix]
    h = g["h"]
    out = dict(y=y)
    ref = read("fit", store)
    for k, tr, te in folds(b, o["src"][ix]):
        out[k + "direct"] = ref[k + "direct"]
        qs = probs(k, c, z)
        for name, a in offers(o, g, d):
            event = group(g, z["y"][:, 2, None] * a).sum(1)
            logit, coef = branch(x, y, event, r, tr, te)
            base = expit(logit)
            change = expit(logit[h] + (coef[h] * a).sum(1)) - base[h]
            for tag, q in qs.items():
                out[k + name + tag] = base + np.bincount(h, q * change)
                out[k + name + tag + "flat"] = base + np.bincount(h, uniform(g, q) * change)
        np.testing.assert_allclose(out[k + "accesssplit"], ref[k + "trueaccesssplit"])
        np.testing.assert_allclose(out[k + "plainsplit"], ref[k + "realsplit"], atol=1e-6)
        print(k, flush=True)
    np.savez(store("isolate"), **out)


if __name__ == "__main__":
    main()
