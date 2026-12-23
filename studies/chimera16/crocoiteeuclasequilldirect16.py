"""Compare with round models that receive the same fresh snapshots."""

import numpy as np
import pandas as pd
from crocoiteeuclasequillnet16 import features
from crocoiteeuclasequillprice16 import (
    OUT,
    SPLITS,
    TAIL,
    integrate,
    load,
    losses,
    models,
    old,
    path,
    prices,
    score,
    shift,
    spread,
    table,
    units,
)


def state(a, h, name):
    x = features(a, h, name)
    return x[:, :5].sum(1) - x[:, 5:].sum(1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    empty = np.empty((len(r), 1, 0))
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(path("net")) as net, np.load(old("gradient")) as g, np.load(TAIL) as tail:
        for split in SPLITS:
            k = split + "_"
            t = table(b, a, split, site)
            anchor = tail[k + "finish"]
            for h in (16, 32):
                keep = a[str(h) + "_valid"] & a["ok"]
                tmp = dict(b)
                tmp[k + "tr"] = b[k + "tr"] & keep
                pred = models(net, g[split] * 1.025, k, h)
                ref = integrate(t, pred["initial"])
                name = "cue" if h == 16 else "base"
                p = integrate(t, pred[name + "_half"])
                refresh = shift(anchor, p, ref, 1)
                vals = dict(mist=anchor, refresh=refresh, survival=shift(anchor, integrate(t, pred["prior"]), ref, 1))
                if h == 16:
                    for j in ("test_wrong", "test_move", "test_prior", "test_help", "test_change", "base_half"):
                        vals[j] = shift(anchor, integrate(t, pred[j]), ref, 1)
                for key in (name,):

                    def fit(x, tmp=tmp, split=split):
                        return prices(tmp, split, np.c_[site, x], empty[:, 0], empty)[:, 0]

                    x = state(a, 0, key)
                    y = state(a, h, key)
                    init = fit(x)
                    fresh = fit(y)
                    vals[key + "_direct"] = fresh
                    vals[key + "_delta"] = shift(anchor, fresh, init, 1)
                    vals[key + "_halfdelta"] = shift(anchor, fresh, init, 0.5)
                    vals[key + "_both"] = shift(anchor, fit(np.c_[x, y - x]), init, 1)
                    vals[key + "_blend"] = shift(refresh, fresh, init, 0.5)
                values = {j: losses(b["win"], v) for j, v in vals.items()}
                groups = units(dict(r=ids), r, dict(all=keep))
                score(rows, d, groups, split, "tick" + str(h), values, ["brier", "log"], "refresh")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequilldirect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
