"""Reconcile horizon-specific estimates while preserving monotone cumulative pair risk."""

import numpy as np
import pandas as pd
from crocoiteeuclasezephyrscore16 import END, OUT, SPLITS, cumulative, load, loss, path, reference, score, store, units

ENDS = (64, 96, 128)


def combine(old, raw):
    p, q, r = old
    a, b, c = raw
    yield "old", old
    yield "race", raw
    yield "clip", [np.minimum(a, q), q, r]
    start = np.minimum(a, r)
    yield "cap", [start, np.maximum(start, q), r]
    # Preserve each pair's old conditional chance of landing in the middle bin given a later kill.
    remain = (q - p) / (r - p).clip(1e-12)
    yield "residual", [start, start + (r - start) * remain, r]
    fraction = a / c.clip(1e-12)
    yield "clock", [r * fraction, r * (b / c.clip(1e-12)), r]
    # Find common odds shift to preserve the marginal imminent-event probability under pair caps.
    left = np.full((len(a), 1), -18.0)
    right = -left
    target = np.minimum(a.sum(1, keepdims=True), r.sum(1, keepdims=True))
    for _ in range(27):
        mid = (left + right) * 0.5
        early = r * a / (a + (c - a) * np.exp(-mid)).clip(1e-16)
        low = early.sum(1, keepdims=True) < target
        left = np.where(low, mid, left)
        right = np.where(low, right, mid)
    yield "balance", [early, early + (r - early) * remain, r]
    for w in (0.25, 0.5, 0.75, 1):
        new = p * (1 - w) + a * w
        ratio = (1 - new.sum(1, keepdims=True)) / (1 - p.sum(1, keepdims=True)).clip(1e-8)
        yield "prefix" + str(round(100 * w)), [new, new + (q - p) * ratio, new + (r - p) * ratio]


def intervals(values):
    x = np.stack(values, 2)
    result = np.diff(x, axis=2, prepend=0)
    assert result.min() > -1e-6 and (x.sum(1) <= 1.000001).all()
    return result.clip(0)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"].astype(float)
    groups = units(dict(r=ids), r, dict(all=a["32_valid"] & a["ok"]))
    with np.load(store("net")) as net:
        for split in SPLITS:
            ref = reference(split, a)
            raw = list(cumulative(net, split, "cue", ENDS))
            vals = [{} for _ in range(4)]
            for name, values in combine(ref, raw):
                intervals(values)
                for j, h in enumerate(ENDS):
                    vals[j][name] = loss(a, y, values[j], h)
                vals[3][name] = np.mean([vals[j][name] for j in range(3)], axis=0)
            for j, h in enumerate((*ENDS, "mean")):
                score(rows, d, groups, split, "tick" + str(h), vals[j], END, "old")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrjoin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
