"""Blend a survival forecast and its auxiliary order scores by replacing
link shares at different levels, then propagate every surviving roster."""

import numpy as np
from crocoiteeuclaseopalnet16 import DATA, OUT, SPLITS, compile_process, integrate
from crocoiteeuclaseopalnet16 import FILE as NET

FILE = OUT / "crocoiteeuclaseopalmix-local.npz"
MODES = ("base", "victim", "team", "global", "inverse", "partial", "ordered")


def change(rate, h, mode):
    if mode == "base":
        return rate
    n = len(rate)
    # Normalize action scores across possible shooters, across one whole
    # victim side, or across both. Keep the corresponding time curve.
    groups = {"victim": 10, "team": 2}.get(mode, 1)
    v = rate.reshape(n, groups, -1, 4)
    total = v.sum(2, keepdims=True)
    score = h.reshape(n, groups, -1, 1)
    prob = score / score.sum(2, keepdims=True).clip(min=1e-20)
    if mode == "inverse":
        prob = v / v.sum(2, keepdims=True).clip(min=1e-20)
        total = total / total.sum(3, keepdims=True).clip(min=1e-20) * np.log1p(score.sum(2, keepdims=True))
    if mode == "ordered":
        total = total / total.sum(3, keepdims=True).clip(min=1e-20) * np.log1p(score.sum(2, keepdims=True))
    result = (prob * total).reshape(rate.shape)
    if mode == "partial":
        result = (rate + result) / 2
    if mode not in ("inverse", "ordered"):
        np.testing.assert_allclose(result.sum((1, 2)), rate.sum((1, 2)), atol=1e-9)
    return result


def main():
    call = compile_process(rosters=True)
    out = {}
    with np.load(NET) as a, np.load(DATA) as z:
        b = dict(z)
        for split in SPLITS:
            key = split + "_split"
            rate = a[key + "_rate"].astype(float)
            h = a[key + "_seq"].astype(float)
            for mode in MODES:
                x = change(rate, h, mode)
                k = split + "_" + mode
                out[k] = integrate(call, x, b)
                out[k + "_rate"] = x.astype("f")
                out[k + "_seq"] = h
                if mode == "base":
                    np.testing.assert_array_equal(out[k], a[key])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
