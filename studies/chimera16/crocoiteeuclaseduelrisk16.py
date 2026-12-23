"""Joint mortality at fixed individual probabilities."""

import numpy as np
from crocoiteeuclaseduelnet16 import FILE as NET
from crocoiteeuclaseduelnet16 import PAIR, ROOT
from crocoiteeuclasejointcouple16 import NET as ACTOR
from crocoiteeuclasejointcouple16 import select

FILE = ROOT / "crocoiteeuclaseduelrisk-local.npz"


def align(a, p, f, key):
    one, two, risk = select(a, p, key)
    pair = (f["t"] * 10 + f["u"]) * 10 + f["v"]
    ix = np.searchsorted(pair, (np.arange(len(one)) * 10 + a["u"][one]) * 10 + a["u"][two])
    np.testing.assert_array_equal(f["u"][ix], a["u"][one])
    np.testing.assert_array_equal(f["v"][ix], a["u"][two])
    np.testing.assert_array_equal(f["t"][ix], np.arange(len(one)))
    dead = a[key + "full"][:, 4].astype(float)
    return ix, one, two, risk, dead[one], dead[two]


def adjust(x, y, ab):
    return ab.clip(np.maximum(x + y - 1, 0), np.minimum(x, y))


def odds(x, y, ratio):
    lo = np.maximum(0, x + y - 1)
    hi = np.minimum(x, y)
    for _ in range(42):
        p = (lo + hi) / 2
        left = p * (1 - x - y + p)
        right = ratio * (x - p) * (y - p)
        lo = np.where(left < right, p, lo)
        hi = np.where(left < right, hi, p)
    return 0.5 * (lo + hi)


def rates(f, key, ix, x, y):
    base = x * y
    low = np.maximum(x + y - 1, 0)
    bound = np.minimum(x, y)
    spread = base - low
    v = f[key + "full"][ix].astype(float)
    w = f[key + "repeat"][ix].astype(float)
    pp = dict(independent=base, strong=base - 0.75 * spread, half=base - 0.5 * spread, quarter=base - 0.25 * spread)
    for mode in ("full", "freeze", "wrong", "solo", "mute", "direct", "repeat"):
        p = f[key + mode][ix].astype(float)
        pp[mode] = adjust(x, y, p[:, 0])
    mean = 0.5 * (v + w)
    both = mean[:, 0]
    marginal = mean[:, 5] * mean[:, 6]
    ratio = (both / marginal.clip(1e-9)).clip(0.001, 100)
    pp.update(
        learned=adjust(x, y, both),
        branches=adjust(x, y, mean[:, 1] + mean[:, 2]),
        ratio=adjust(x, y, base * ratio),
        soft=odds(x, y, ratio),
        fixed_odds=odds(x, y, 0.1),
        blend=0.5 * (pp["strong"] + adjust(x, y, both)),
    )
    for k, p in pp.items():
        assert np.all(p >= low - 1e-8) and np.all(p <= bound + 1e-8), k
    return pp


def main():
    with np.load(ACTOR) as a, np.load(PAIR) as p, np.load(NET) as f:
        out = {k: f[k] for k in ("q", "j", "s")}
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            ix, one, two, risk, x, y = align(a, p, f, key)
            targets = f["y"][ix]
            np.testing.assert_array_equal(targets[:, 0], a["dead"][one] & a["dead"][two])
            for name, val in dict(index=ix, one=one, two=two, risk=risk, x=x, y=y, targets=targets).items():
                out[key + name] = val
            for name, val in rates(f, key, ix, x, y).items():
                out[key + "joint_" + name] = val
            print(split, (risk >= 0.4).sum(), targets[risk >= 0.4].sum(0))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
