"""Refit both endpoints with the same historical-position features."""

import numpy as np
from crocoiteeuclasequillnet16 import pack
from crocoiteeuclasevergenet16 import SPLITS, batches, gpu, load, local, path, predict, solve, store

MODES = (
    "near",
    "seen",
    "ally",
    "shot",
    "step",
    "give",
    "past",
    "wrong",
    "stale",
    "current",
    "reverse",
    "nogain",
    "visual",
)


def features(f, g, tick, tag):
    k = str(tick) + "_"
    x = f[k + "dosemotion"]
    v = g[k + (tag if tag in ("wrong", "stale", "current", "reverse") else "past")]
    if tag in MODES[:6]:
        j = MODES.index(tag)
        v = v[:, :, list(range(6)) + (list(range(6 * j, 6 * j + 6)) if j else [])]
    if tag == "visual":
        v = v[:, :, :18]
    if tag == "nogain":
        v = v[:, :, np.arange(36) % 6 < 4]
    return np.dstack([x, v])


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
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
