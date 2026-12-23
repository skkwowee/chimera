"""Conditional first gun kill hazards on successive intervals, using a frozen observation."""

import numpy as np
from crocoiteeuclaseyarrownet16 import OUT, features, fit, gpu, load, path, prev


def store(key):
    return OUT / ("crocoiteeuclasezephyr" + key + "-local.npz")


def hazards(b, a, f, raw, h, limits, out, tag):
    x = gpu(np.dstack([np.ones_like(raw[:, :, :1]), raw]))
    start = h
    for end in limits:
        keep = a[f"{h}_valid"] & a["ok"] & (a["lag"] > start)
        target = f["y"] & (a["lag"] <= end)[:, None]
        assert np.array_equal(target[keep].any(1), a["lag"][keep] <= end)
        for split, p in fit(b, dict(mask=f["mask"], y=target), x, keep).items():
            out[f"{split}_{tag}_{end}"] = p
        print(tag, start, end, keep.sum(), target[keep].sum())
        start = end


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prev("data")) as f:
        cache = dict(f)
    out = {}
    for tag in ("cue", "help", "shuffle"):
        hazards(b, a, cache, features(cache, 32, tag), 32, (64, 96, 128), out, tag)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
