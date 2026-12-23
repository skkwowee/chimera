"""Separate conditional casualty side from the matched all-read three-class problem."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import losses, score, units
from crocoiteeuclasejoltside16 import OUT, SPLITS, data, inlet, load, store


def forecasts(split, base, a, c):
    key = split + "_"
    m = base.sum(1)
    p = base[:, 25:].sum(1) / m.clip(1e-15)
    yield "inlet", p
    yield "coin", np.full_like(p, 0.5)
    for bank in (a, c):
        for k in bank:
            if not k.startswith(key):
                continue
            x = bank[k]
            if x.ndim == 2:
                x = x[:, 25:].sum(1)
            yield k[len(key) :], x
            if k[len(key) :] in ("context", "contextSide", "stock_pool", "link_pool", "guard_pool", "guard_round"):
                yield k[len(key) :] + "Half", 0.5 * (p + x)


def main():
    b, z, d, _ = load()
    f = data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    keep = f["keep"]
    hit = f["y"].any(1)
    y = f["y"][:, 25:].sum(1).astype(float)
    groups = units(dict(r=ids), r, dict(all=keep))
    given = units(dict(r=ids), r, dict(first=keep & hit))
    rows = []
    with np.load(store("side")) as a, np.load(store("team")) as c, np.load(inlet("roll")) as ref:
        for split in SPLITS:
            base = ref[split + "_turn_first"]
            m = base.sum(1)
            vals = {}
            sides = {}
            for name, p in forecasts(split, base, a, c):
                signed = m * (2 * p - 1)
                vals[name] = np.c_[
                    (m * p - y) ** 2 + (m * (1 - p) - (hit - y)) ** 2 + (m - hit) ** 2, (signed - (2 * y - hit)) ** 2
                ]
                sides[name] = np.c_[losses(y, p), ((p >= 0.5) != y).astype(float)]
            for refname in ("inlet", "link_pool", "guard_pool", "context"):
                score(rows, d, groups, split, "live", vals, ["law", "signed"], refname)
                score(rows, d, given, split, "given", sides, ["side", "log", "error"], refname)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejoltscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
