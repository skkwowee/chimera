"""Do more accurate survival marginals translate to better round forecasts?"""

import numpy as np
import pandas as pd
from crocoiteeuclasecordmix16 import losses, score, shift, units
from crocoiteeuclasedriftlive16 import models
from crocoiteeuclaseemberhazard16 import OUT, SPLITS, TIMES, drift, load, store
from crocoiteeuclaseopalinerace16 import m


def mass(i, j, p, n):
    slots = np.zeros((n, 2, 5))
    slots[i, j // 5, j % 5] = p.clip(0, 1)
    prob = np.ones((n, 2, 1))
    for a in slots.transpose(2, 0, 1):
        u = prob * a[:, :, None]
        prob = np.pad(prob - u, ((0, 0), (0, 0), (0, 1))) + np.pad(u, ((0, 0), (0, 0), (1, 0)))
    joint = prob[:, 0, :, None] * prob[:, 1, None, :]
    net = np.column_stack([joint.diagonal(k, axis1=1, axis2=2).sum(1) for k in range(-5, 6)])
    np.testing.assert_allclose(net.sum(1), 1)
    np.testing.assert_allclose(net @ np.arange(-5, 6), slots[:, 1].sum(1) - slots[:, 0].sum(1), atol=1e-10)
    return net


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(drift("data")) as f:
        f = dict(f)
    with np.load(drift("clock")) as c:
        c = dict(c)
    with np.load(drift("stream")) as v:
        v = dict(v)
    rows = []
    y = b["win"]
    grid = np.arange(-5, 6)
    with (
        np.load(drift("slot")) as bank,
        np.load(store("volume")) as vol,
        np.load(store("hazard")) as haz,
        np.load(drift("ablate")) as anchor,
    ):
        for delay in TIMES:
            k = str(delay) + "_"
            i, j = bank[k + "row"], bank[k + "slot"]
            keep = c[k + "live"]
            groups = units(dict(r=ids), r, dict(all=keep))
            s = next(s for name, s, e in models(f, c, v, delay) if name == "flags")
            delta = c[k + "net"][:, 1]
            for split in SPLITS:
                price = np.zeros((len(y), 11))
                for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                    train = tr & keep
                    x, st = m.transform(s, train)
                    w = m.logistic(np.c_[x, 4 * delta[train]], y[train], penalty=120)
                    price[te] = m.expit((st(s[te]) @ w[:-1])[:, None] + 4 * grid * w[-1])
                key = k + split + "_"
                base = anchor[key + "flags"]
                vals = {}
                for name, p in [
                    ("ridge", bank[key + "response"]),
                    ("hazard", haz[split + "_" + k + "response"]),
                    ("total", vol[key + "total"]),
                ]:
                    law = mass(i, j, p[:, 2], len(y))
                    win = (law * price).sum(1)
                    if name == "ridge":
                        ref = win
                    q = shift(base, win, ref, 1)
                    vals[name] = np.c_[((law - (grid == delta[:, None])) ** 2).sum(1), losses(y, win), losses(y, q)]
                for refname in ("ridge", "hazard"):
                    score(rows, d, groups, split, str(delay), vals, ["count", "raw", "rawlog", "win", "log"], refname)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseemberprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
