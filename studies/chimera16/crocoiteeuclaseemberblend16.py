"""Compare independence and two-kill truncation on identical net count and winner tasks."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordmix16 import losses, score, shift, units
from crocoiteeuclasedriftlive16 import models
from crocoiteeuclaseemberhazard16 import OUT, SPLITS, drift, load, store
from crocoiteeuclaseemberprice16 import mass
from crocoiteeuclaseopalinerace16 import m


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
    with np.load(drift("slot")) as bank, np.load(store("volume")) as vol, np.load(drift("ablate")) as anchor:
        with np.load(store("pair")) as tmp:
            valid = tmp["keep"]
        with np.load(store("roll")) as tmp:
            laws = dict(tmp)
        for delay in [192]:
            k = str(delay) + "_"
            i, j = bank[k + "row"], bank[k + "slot"]
            keep = valid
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
                pool = mass(i, j, vol[key + "total"][:, 2], len(y))
                event = laws[split + "_response_law"] @ np.eye(11)[5 + np.array([0, -1, 1, 0, -2, 0, -2, 0, 2, 0, 2])]
                half = 0.5 * (pool + event)
                ridge = mass(i, j, bank[key + "response"][:, 2], len(y))
                ref = (ridge * price).sum(1)
                tilt = event.copy()
                # Match the marginal forecast mean by exponential tilting a mixture with full support.
                target = pool @ grid
                lo, hi = np.full(len(y), -16.0), np.full(len(y), 16.0)
                for _ in range(36):
                    mid = (lo + hi) * 0.5
                    tilt = half * np.exp(mid[:, None] * grid)
                    tilt /= tilt.sum(1, keepdims=True)
                    small = tilt @ grid < target
                    lo = np.where(small, mid, lo)
                    hi = np.where(small, hi, mid)
                np.testing.assert_allclose(tilt @ grid, target, atol=1e-7)
                for name, law in [("ridge", ridge), ("pool", pool), ("event", event), ("half", half), ("tilt", tilt)]:
                    win = (law * price).sum(1)

                    q = shift(base, win, ref, 1)
                    vals[name] = np.c_[((law - (grid == delta[:, None])) ** 2).sum(1), losses(y, win), losses(y, q)]
                for refname in ("ridge", "pool", "event"):
                    score(rows, d, groups, split, str(delay), vals, ["count", "raw", "rawlog", "win", "log"], refname)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseemberblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
