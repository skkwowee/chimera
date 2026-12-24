"""Marginalize the forecast opening before scoring response, survival and round win."""

import numpy as np
from crocoiteeuclasebatisteedge16 import edge
from crocoiteeuclasebatistefit16 import bob, data, folds, predict, read, store
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasespooldata16 import store as spool


def main():
    b, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    i, keep, fields, labels, dt, sustain = edge(o, t, f)
    z = read("edge", store)
    so = read("data", spool)
    team = read("field", spool)["now"][so["lag"] == 32]
    np.testing.assert_array_equal(so["tick"][so["lag"] == 32], o["tick"])
    r = o["r"][i]
    y = np.c_[labels["trade"], labels["death"], o["win"][i]]
    out = dict(y=y)
    for k, tr, te in folds(b, o["src"][i]):
        w = tr[:, keep] / np.bincount(r[keep])[r[keep]]
        w *= 500 / w.sum(1, keepdims=True)
        for name in ["shape", "both"]:
            direct = []
            pred = {key: [] for key in ["oracle", "shape", "both", "old", "wrong"]}
            for h, a in enumerate(y.T):
                side = np.where(t["j"][t["ally"]] >= 5, 1, -1)
                event = labels["line"] * (side if h == 2 else 1)
                x = fields[name] if h != 2 else team[i]
                direct.append(predict(x, a, r, tr, te, keep, 10))
                coef = fit(np.c_[x, event][keep], a[keep], w, 10)[te]
                base = coef[:, 0] + (coef[:, 1:-1] * x).sum(1)
                p0 = expit(base)
                p1 = expit(base + coef[:, -1] * (side if h == 2 else 1))
                for key in pred:
                    q = labels["line"] if key == "oracle" else z[k + key][:, 0]
                    pred[key].append(p0 + (p1 - p0) * q)
            out[k + name] = np.column_stack(direct)
            for key in pred:
                out[k + name + "_" + key] = np.column_stack(pred[key])
        print(k, flush=True)
    np.savez(store("chain"), **out)


if __name__ == "__main__":
    main()
