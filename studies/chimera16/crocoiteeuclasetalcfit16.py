"""Estimate post-landmark tactical pressure with matched 125 ms transitions."""

import numpy as np
from crocoiteeuclasetalcnet16 import SPLITS, batches, cache, gpu, load, local, pack, path, predict, solve

MODES = ("base", "speed", "history", "real", "wrong", "stale", "reverse", "noaudio")


def state(f, g, h, tag):
    k = str(h) + "_"
    x = f[k + "dosemotion"]
    if tag == "base":
        return x
    x = np.dstack([x, g[k + "speed"]])
    if tag == "speed":
        return x
    x = np.dstack([x, g[k + "history"]])
    if tag == "history":
        return x
    return np.dstack([x, g[k + tag]])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    out = {}
    keep = a["ok"] & a["32_valid"]
    y = gpu(a["y"])
    with np.load(local("flash")) as f, np.load(cache("graph")) as g:
        for tag in MODES:
            for h in (0, 32):
                x = gpu(state(f, g, h, tag))
                for split in SPLITS:
                    dest = np.zeros_like(a["y"], float)
                    for tr, te in batches(b, split):
                        w = solve(x, live, y, tr & keep)
                        pack(dest, predict(x, live, w), te)
                    dest[~a["32_valid"]] = 0
                    assert np.isfinite(dest).all()
                    out[f"{split}_{h}_{tag}"] = dest
                print(tag, h)
    np.savez(cache("fit"), **out)


if __name__ == "__main__":
    main()
