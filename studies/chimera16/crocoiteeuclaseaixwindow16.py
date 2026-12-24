"""Given opening identities, forecast individual returns and wall clearance from pre-opening reads."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import fit, folds
from crocoiteeuclaseaixsight16 import candidates, data, read, store, weave
from crocoiteeuclasesateentime16 import OUT, compare
from scipy.special import expit, logit


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    z = read("field", store)
    label = read("sight", store)
    idx = candidates(a)
    np.testing.assert_array_equal(idx, label["idx"])
    i, u, v = [a[k][idx] for k in ("i", "u", "v")]
    r = a["r"][i]
    test = i < len(src)
    clear = label["visible"][:, 0]
    assert np.all(i[1:] >= i[:-1])
    alt = np.arange(len(i)) + 1
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    alt[np.r_[start[1:] - 1, len(i) - 1]] = start
    assert (i == i[alt]).all()
    base = np.c_[z["base"][idx, :5], clear, a["smoke0"][i, u, v], a["flash0"][i, u].clip(0, 1)]
    move = z["move"][idx]
    core = np.c_[base, move]
    signals = np.c_[z["gun"][idx, :2], z["foot"][idx, :2]]
    pos = a["x"][i, -1, :, 2:5]
    j = np.arange(len(i))
    victim = pos[j, a["victim"][i]]
    helper = pos[j, u]
    shooter = pos[j, v]

    def length(x):
        return np.linalg.norm(x, axis=1)

    delta = victim - helper
    axis = shooter - helper
    gap = length(delta)
    cross = (delta * axis).sum(1) / (gap * length(axis)).clip(1)
    shape = np.c_[np.log1p(gap), np.exp(-gap / 300), np.log1p(length(shooter - victim)), cross, cross**2]
    y = a["responder"][i] == u
    sight = label["visible"][:, 1:].any(1)
    print(
        "scheduled, returns, clear, ever, returns with sight",
        test.sum(),
        sum(test & y),
        sum(test & clear),
        sum(test & sight),
        sum(test & y & sight),
    )
    rows = []
    for k, tr, te in folds(b, a["src"]):
        w = tr[:, i].astype("f") / np.bincount(r)[r].astype("f")
        models = dict(
            shape=np.c_[base, shape],
            fake=np.c_[base, shape[alt]],
            state=base,
            move=core,
            swap=np.c_[base, move[alt]],
            cue=np.c_[core, signals],
        )
        pred = {}
        for endpoint, target in [("sight", sight), ("trade", y)]:
            pred[endpoint] = {tag: fit(x, target, w, te[i]) for tag, x in models.items()}

        def odds(p):
            return logit(p.clip(1e-5, 1 - 1e-5))

        for name in ("move", "swap", "cue", "shape"):
            pred["trade"]["via" + name] = expit(
                odds(pred["trade"]["move"]) + 0.5 * (odds(pred["sight"][name]) - odds(pred["sight"]["state"]))
            )
        for scope, take in dict(all=test, blocked=test & ~clear, multi=test & (alt != np.arange(len(i)))).items():
            if k == "strict_":
                print(scope, take.sum(), sum(take & y), sum(take & sight))
            for endpoint, target in [("sight", sight), ("trade", y)]:
                vals = {tag: ((p - target) ** 2)[:, None] for tag, p in pred[endpoint].items()}
                plans = [("shape", "state"), ("shape", "fake"), ("move", "state"), ("move", "swap"), ("cue", "move")]
                if endpoint == "trade":
                    plans += [("viashape", "shape"), ("viamove", "move"), ("viamove", "viaswap"), ("viacue", "move")]
                compare(rows, d, r, take, 0, scope, k[:-1], vals, plans, [endpoint])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixwindow.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
