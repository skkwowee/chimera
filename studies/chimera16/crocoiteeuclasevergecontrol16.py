"""Isolate occluded range and step-source alignment controls."""

import numpy as np
from crocoiteeuclasequillnet16 import pack
from crocoiteeuclasevergenet16 import SPLITS, batches, gpu, load, local, path, predict, solve, store

MODES = ("rotstep", "lagstep", "nowstep", "backstep", "range", "currentnear", "blindturn")


def features(f, g, tick, tag):
    k = str(tick) + "_"
    x = f[k + "dosemotion"]
    past = g[k + "past"]
    if tag == "range":
        return np.dstack([x, past[:, :, :2]])
    if tag == "currentnear":
        return np.dstack([x, g[k + "current"][:, :, :6]])
    if tag == "blindturn":
        return np.dstack([x, past[:, :, 2:6]])
    key = dict(rotstep="wrong", lagstep="stale", nowstep="current", backstep="reverse")[tag]
    return np.dstack([x, past[:, :, :6], g[k + key][:, :, 24:30]])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    keep = a["32_valid"] & a["ok"]
    out = {}
    with np.load(local("flash")) as f, np.load(store("memory")) as g:
        for tag in MODES:
            for tick in (0, 32):
                x = gpu(features(f, g, tick, tag))
                for split in SPLITS:
                    p = np.zeros_like(a["y"], float)
                    for tr, te in batches(b, split):
                        w = solve(x, live, y, tr & keep)
                        pack(p, predict(x, live, w), te)
                    assert not p[~a["live"]].any() and np.isfinite(p).all()
                    out[f"{split}_{tick}_{tag}"] = p
                print(tag, tick)
    np.savez(store("control"), **out)


if __name__ == "__main__":
    main()
