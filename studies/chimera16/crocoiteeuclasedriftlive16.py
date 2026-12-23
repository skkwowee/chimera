"""Refit signed future advantage with continuous demo actions and sparse geometry."""

import numpy as np
from crocoiteeuclasedriftclock16 import DELAYS, load, store
from crocoiteeuclasedriftnet16 import SPLITS, fit, gpu


def models(f, c, d, delay):
    k = str(delay) + "_"
    idx = c[k + "new"]
    age = c[k + "age"][:, None]
    decay = np.exp(-age / 48)
    s = np.c_[f["32_state"][idx], c[k + "clock"], d[k + "hp"]]
    early = d[k + "early"]
    recent = d[k + "recent"]
    flags = np.c_[early, recent]
    yield "hp", s, None
    yield "flags", s, flags
    yield "stale", s, np.c_[d[k + "stale"], early]
    for name, cols in (("step", [0, 1]), ("shot", [2, 3]), ("damage", [4, 5, 6, 7]), ("sound", [0, 1, 2, 3])):
        yield name, s, np.c_[early[:, cols], recent[:, cols]]
    for name in ("react", "wrong", "reverse"):
        yield name, s, np.c_[flags, d[k + name]]
    yield "sight", s, np.c_[flags, f["32_geometry"][idx] * decay]
    yield "combo", s, np.c_[flags, d[k + "react"], f["32_geometry"][idx] * decay]


def main():
    b, _, _, _ = load()
    with np.load(store("data")) as f:
        f = dict(f)
    with np.load(store("clock")) as c:
        c = dict(c)
    with np.load(store("stream")) as d:
        d = dict(d)
    out = {}
    for delay in DELAYS:
        k = str(delay) + "_"
        keep = c[k + "live"]
        y = c[k + "net"]
        target = np.c_[b["win"], y, y > 0, y < 0].astype(float)
        for name, s, fields in models(f, c, d, delay):
            x = gpu(s if fields is None else np.c_[s, fields])
            for split in SPLITS:
                out[k + split + "_" + name] = fit(b, split, x, target, keep, s.shape[1])
        print(delay)
    np.savez(store("live"), **out)


if __name__ == "__main__":
    main()
