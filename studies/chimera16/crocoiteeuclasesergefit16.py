"""Test loss of leading and backup routes, slack and crossfire at the death read."""

import numpy as np
from crocoiteeuclasesergeremove16 import read, spool, store, voile
from crocoiteeuclasevoilefit16 import data, folds, predict
from crocoiteeuclasevoileteam16 import branch, expit, group


def panel():
    o = read("data", spool)
    g = read("grid", voile)
    z = read("race", voile)
    c = read("split", voile)
    ix = g["ix"]
    d = read("remove", store)
    x = read("field", spool)["base"][ix]
    return o, g, z, c, ix, d, x


def probs(k, c, z):
    l, r = c["left"], c["right"]
    q = z[k + "now"][:, 2].copy()
    mass = q[l] + q[r]
    q[l] = mass * c[k + "now"][:, 2]
    q[r] = mass - q[l]
    return dict(split=q, raw=z[k + "now"][:, 2], oracle=z["y"][:, 2], swap=z[k + "swap"][:, 2], old=z[k + "old"][:, 2])


def designs(o, g, d):
    h = g["h"]
    v = g["b"]
    ix = g["ix"]
    count = o["live"][ix].reshape(-1, 2, 5).sum(2)[h, v // 5]
    side = np.where(v < 5, 1, -1)
    scarcity = np.c_[side, side / count]
    yield "scarce", scarcity
    for tag, j in [("true", v), ("other", d["alt"][h, v])]:
        a = d["current"][h, j]
        b = d["moving"][h, j]
        for name, features in [
            ("access", a[:, :2]),
            ("equipped", a[:, :4]),
            ("clock", a[:, 7:10]),
            ("cover", a[:, 4:7]),
            ("move", b[:, :2]),
            ("all", a),
        ]:
            yield tag + name, np.c_[scarcity, features]


def main():
    b, *_ = data()
    o, g, z, c, ix, d, x = panel()
    ref = read("cost", voile)
    r = o["r"][ix]
    y = o["win"][ix]
    h = g["h"]
    out = dict(y=y)
    for k, tr, te in folds(b, o["src"][ix]):
        for tag in ["direct", "realsplit", "realnow", "realoracle"]:
            out[k + tag] = ref[k + tag]
        out[k + "context"] = predict(np.c_[x, d["currentbase"]], y, r, tr, te, r >= 0, 10)
        for name, a in designs(o, g, d):
            event = group(g, z["y"][:, 2, None] * a).sum(1)
            logit, coef = branch(x, y, event, r, tr, te)
            base = expit(logit)
            change = expit(logit[h] + (coef[h] * a).sum(1)) - base[h]
            for tag, q in probs(k, c, z).items():
                out[k + name + tag] = base + np.bincount(h, q * change)
        np.testing.assert_allclose(out[k + "scarcesplit"], ref[k + "scarcesplit"], atol=1e-7)
        print(k, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
