"""Calibrate the six path probabilities from nested predictions.
Retain each class's conditional outcome law. No access to outer labels."""

import numpy as np
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseopalscore16 import labels
from crocoiteeuclasequartzprice16 import INNER, OUT, SPLITS, load, transform

FILE = OUT / "crocoiteeuclasequartzadjust-local.npz"


def classes(b, z):
    i, _, _, valid, tie = order(b)
    trade, streak, times, _, _ = labels(b, z)
    role = np.where(
        valid, np.select([trade, streak, i[:, 0] // 5 != i[:, 1] // 5], [2, 3, 4], 5), (times[:, 0] <= 128).astype(int)
    )
    return np.eye(6)[role], tie


def calibrate(train, test, target, mode):
    start = 2 if mode in ("fixed", "conditional") else 0
    p = train[:, start:]
    q = test[:, start:]
    y = target[:, start:]
    # When conditioning on multiple deaths, fit class fractions on
    # the actual multiples, then multiply by predicted multi probability.
    weight = y.sum(1) if mode == "conditional" else p.sum(1)
    slope = np.ones(p.shape[1])
    observed = y.sum(0)
    for _ in range(12):
        v = p * slope
        expected = (v * (weight / v.sum(1).clip(1e-100))[:, None]).sum(0)
        slope *= ((observed + 15) / (expected + 15)) ** 0.8
        slope /= slope.max()
        if mode == "trade":
            slope[[0, 1, 3, 4, 5]] = slope[[0, 1, 3, 4, 5]].mean()
    w = q * slope
    out = test.copy()
    out[:, start:] = w * (q.sum(1) / w.sum(1).clip(1e-100))[:, None]
    return out


def main():
    b, z, _, _ = load()
    target, tie = classes(b, z)
    out = {}
    with np.load(INNER) as a:
        for split in SPLITS:
            key = split + "_"
            nested = a[split]
            y = target
            outer = transform(a[key + "outer"])
            for j, (tr, te) in enumerate(zip(b[key + "tr"], b[key + "te"], strict=True)):
                use = tr & ~tie
                inner = transform(nested[j, use].astype(float))
                for ix, label in enumerate(["raw", "mix"]):
                    train = inner[ix][:, :, 0]
                    test = outer[ix][te, :, 0]
                    for mode in ("plain", "all", "fixed", "conditional", "trade"):
                        k = key + label + mode
                        if k not in out:
                            out[k] = np.full(y.shape, np.nan)
                        out[k][te] = test if mode == "plain" else calibrate(train, test, y[use], mode)
            print(split, flush=True)
    for v in out.values():
        assert np.isfinite(v).all() and v.min() >= 0
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-8)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
