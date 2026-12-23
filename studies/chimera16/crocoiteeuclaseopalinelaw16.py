"""Calibrate directed links before integration, preserving live-player constraints."""

import os

import numpy as np
from crocoiteeuclasenovalaw16 import MASK, OUT, SPLITS, compile_process, inputs, integrate
from crocoiteeuclasenovalaw16 import path as previous


def path(name):
    return OUT / ("crocoiteeuclaseopaline" + name + "-local.npz")


COMMON = ("base", "down", "half", "up", "double", "early", "late", "weak", "strong")


def rates(name, x):
    offsets = dict(base=1, down=0.9, half=1.05, up=1.1, double=1.2, early=[1.2, 1.2, 1, 1], late=[1, 1, 1.2, 1.2])
    if name in offsets:
        return x * np.asarray(offsets[name], dtype=x.dtype)
    survival = np.exp(-x.sum((2, 3), keepdims=True))
    if name == "weak":
        return x * (1 + 0.1 * survival)
    if name == "strong":
        return x * (1 + 0.1 * (1 - survival))
    raise KeyError(name)


def main():
    modes = os.environ.get("OPALINE", ",".join(COMMON)).split(",")
    b = inputs()
    call = compile_process(rosters=True)
    with np.load(MASK) as g, np.load(previous("base")) as f:
        n, mask = g["n"], g["m"]
        for name in modes:
            out = {}
            for split in SPLITS:
                k = split + "_"
                if name in COMMON:
                    rate = rates(name, f[split])
                else:
                    with np.load(path(name)) as net:
                        rate = net[split]
                assert (rate >= 0).all() and not rate[~b["mask"]].any()
                v = integrate(call, b, rate, n, mask, g[k + "instant"])
                if name == "base":
                    with np.load(previous("lawbase")) as base:
                        for j, w in v.items():
                            np.testing.assert_allclose(w, base[k + j], atol=1e-8)
                out.update({k + j: x for j, x in v.items()})
            np.savez(path("law" + name), **out)
            print(name)


if __name__ == "__main__":
    main()
