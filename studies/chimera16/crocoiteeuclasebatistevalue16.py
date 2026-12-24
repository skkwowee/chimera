"""Integrate candidate responses and average predictions within opening death."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, designs, folds, predict, read, store
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasespooldata16 import store as spool


def main():
    b, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    z = read("fit", store)
    so = read("data", spool)
    team = read("field", spool)["now"][so["lag"] == 32]
    np.testing.assert_array_equal(so["tick"][so["lag"] == 32], o["tick"])
    keep = t["ally"]
    i = t["i"][keep]
    side = (t["j"][keep] >= 5).astype(float) * 2 - 1
    r = o["r"][i]
    y = o["win"][i]
    label = z["y"][keep]

    def avg(p):
        return np.bincount(i, p) / np.bincount(i)

    def branch(h):
        return np.eye(5)[np.broadcast_to(h, len(i)), :4] * side[:, None]

    out = {}
    opts = dict(designs(f))
    for k, tr, te in folds(b, o["src"][i]):
        assert not tr[te, np.arange(len(i))].any()
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        for tag, x in [
            ("team", team[i]),
            ("move", np.c_[team[i], opts["move"][keep]]),
            ("now", np.c_[team[i], opts["now"][keep]]),
        ]:
            out[k + tag] = predict(x, y, r, tr, te, r >= 0, 10)
            coef = fit(np.c_[x, branch(label)], y, w, 10)[te]
            base = coef[:, 0] + (coef[:, 1:-4] * x).sum(1)
            price = np.column_stack([expit(base + (coef[:, -4:] * branch(h)).sum(1)) for h in range(5)])
            out[k + tag + "oracle"] = price[np.arange(len(i)), label]
            for name in opts:
                out[k + tag + "_" + name] = (price * z[k + name][keep]).sum(1)
        print(k, flush=True)
    np.savez(store("value"), **{k: avg(p) for k, p in out.items()})


if __name__ == "__main__":
    main()
