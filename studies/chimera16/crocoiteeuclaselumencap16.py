"""Competing risks for wounded contacts, censored at two team gun casualties."""

import numpy as np
from crocoiteeuclaseknellprice16 import OUT, drift, load
from crocoiteeuclaseknellrisk16 import SPLITS, data, fit, specs, train
from scipy.special import expit


def store(k):
    return OUT / ("crocoiteeuclaselumen" + k + "-local.npz")


def contact(b, z, v):
    keys = v["r"] * 10**7 + v["read"]
    cur = z["r"][b["s"]].astype(np.int64) * 10**7 + z["t"][b["s"]] + 224
    i = np.searchsorted(keys, cur).clip(max=len(keys) - 1)
    q = np.flatnonzero(keys[i] == cur)
    for name in SPLITS:
        np.testing.assert_array_equal(b[name + "_te"][:, q], b[name + "_te"][:, v["source"][i[q]]])
    return q, i[q]


def labels(v):
    with np.load(drift("clock")) as f:
        lag = f["lag"][v["source"]] - v["delay"][:, None]
    lag = np.where((lag > 0) & (lag <= 192), lag, 193)
    t = np.sort(lag, axis=1)
    keep = ((t[:, 0] == 193) | (t[:, 0] != t[:, 1])) & ((t[:, 1] == 193) | (t[:, 1] != t[:, 2]))
    ix = np.arange(len(t))
    a = lag[ix, v["v"]]
    h = lag[ix, v["g"]]
    np.testing.assert_array_equal(np.c_[a <= 192, h <= 192], v["targets"][:, :2])
    y = np.c_[a <= 192, h <= 192] & (np.c_[a, h] <= t[:, 1, None])
    return keep, y


def main():
    b, _, v = data()
    _, z, _, _ = load()
    q, i = contact(b, z, v)
    keep, y = labels(v)
    print(len(q), keep[i].sum(), keep.sum(), y[keep].sum(0), ((y != v["targets"][:, :2]) & keep[:, None]).sum(0))
    out = {"q": q, "i": i, "keep": keep, "y": y}
    for name, x in specs(v):
        if name not in ("age", "visible", "range", "firing", "other"):
            continue
        for split in SPLITS:
            tr, te = train(b, v, split)
            tr *= keep

            def pred(target, tr=tr, te=te, x=x):
                w = fit(x, target, tr, 100)[te.argmax(0)]
                return expit(w[:, 0] + (w[:, 1:] * x).sum(1))

            out[split + "_" + name] = np.column_stack([pred(t) for t in y.T])
            if name == "visible":
                out[split + "_both"] = pred(y.all(1))
        print(name)
    np.savez(store("cap"), **out)


if __name__ == "__main__":
    main()
